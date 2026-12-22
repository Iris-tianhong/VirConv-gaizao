"""CPU readback of downloaded probe caches and predictions; no model changes."""
import csv
import argparse
import hashlib
import json
import pickle
from pathlib import Path
import numpy as np
from .ground_probe_data import partition
from .oracle import areas, iou3d
from tools.experiments.v14.g2.diagnostic_metrics import detection_rows, detection_summary, paired_detection, write_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('output/v15/baseline_best_ground_probe'))
    parser.add_argument('--cache', type=Path)
    parser.add_argument('--gt-dir', type=Path, help='Fallback GT NPZ directory when candidate cache is not downloaded')
    args = parser.parse_args()
    root = args.root
    cache = args.cache or root/'cache'
    out = root/'local_analysis'
    if out.exists() and any(out.iterdir()):
        raise ValueError('Analysis directory already contains files')
    out.mkdir(exist_ok=True)
    protocol = json.loads((cache/'protocol.json').read_text())
    digest = hashlib.sha256()
    training, ground_truth = {}, {}
    ids = {'train': [], 'val': []}
    for index, path in enumerate(sorted(cache.glob('*/*.npz'))):
        digest.update(path.relative_to(cache).as_posix().encode())
        digest.update(hashlib.sha256(path.read_bytes()).hexdigest().encode())
        split = path.parent.name
        ids[split].append(path.stem)
        with np.load(str(path)) as d:
            for k in ('boxes', 'features', 'tokens', 'target', 'gt', 'logits'):
                if not np.isfinite(d[k]).all():
                    raise ValueError('Nonfinite '+str(path)+' '+k)
            if split == 'train':
                for lo, hi in ((0, 30), (30, 50), (50, 70.4)):
                    use = (d['boxes'][:, 0] >= lo) & (d['boxes'][:, 0] < hi) & d['positive'] & (d['mask'].sum(1) >= 3)
                    training.setdefault((partition(path.stem), lo), []).extend(d['target'][use].tolist())
            else:
                ground_truth[path.stem] = (d['gt'].copy(), d['difficulty'].copy())
        if (index+1) % 1000 == 0:
            print('cache', index+1, flush=True)
    if args.gt_dir is not None:
        if ids['train'] or ids['val']:
            raise ValueError('Fallback requires missing candidate cache')
        for path in sorted(args.gt_dir.glob('*.npz')):
            with np.load(str(path)) as d:
                ground_truth[path.stem] = (d['gt'].copy(), d['difficulty'].copy())
        ids['val'] = sorted(ground_truth)
        assert len(ids['val']) == 3769
    else:
        assert len(ids['train']) == 1200 and len(ids['val']) == 3769
        assert not set(ids['train']) & set(ids['val'])
        assert digest.hexdigest() == protocol['cache_sha256']
    training_rows = []
    for (part, lo), values in sorted(training.items()):
        v = np.array(values)
        training_rows.append(dict(partition=part, x_min=lo, n=len(v),
                                  target_bias=float(v.mean()) if len(v) else None,
                                  original_z_mae=float(abs(v).mean()) if len(v) else None,
                                  original_smooth_l1=float(np.where(abs(v)<1, .5*v*v, abs(v)-.5).mean()) if len(v) else None))
    if training_rows:
        write_csv(out/'training_population.csv', training_rows)
    with (cache/'val_baseline.pkl').open('rb') as f:
        baseline = pickle.load(f)
    all_records, check = {}, {}
    for mode in ('original', 'vehicle', 'ground', 'shuffled'):
        with (root/'evaluation'/(mode+'_predictions.pkl')).open('rb') as f:
            annos = pickle.load(f)
        assert len(annos) == 3769
        records = []
        non_z_changed, score_changed, count_changed = 0, 0, 0
        for index, (ann, base) in enumerate(zip(annos, baseline)):
            fid = str(ann['frame_id'])
            assert fid == ids['val'][index] == str(base['frame_id'])
            p = ann['boxes_lidar'].astype(np.float64)
            g, difficulty = ground_truth[fid]
            g = g.astype(np.float64)
            assert np.isfinite(p).all() and np.isfinite(ann['score']).all()
            if p.shape != base['boxes_lidar'].shape:
                count_changed += 1
            else:
                non_z_changed += int(not np.allclose(p[:, [0,1,3,4,5,6]], base['boxes_lidar'][:, [0,1,3,4,5,6]], rtol=0, atol=1e-6))
                score_changed += int(not np.allclose(ann['score'], base['score'], rtol=0, atol=1e-6))
            if mode == 'original':
                for k in ('boxes_lidar', 'score', 'bbox'):
                    np.testing.assert_array_equal(ann[k], base[k])
            overlap = areas(p, g)
            bev = overlap/np.maximum((p[:, 3]*p[:, 4])[:, None]+(g[:, 3]*g[:, 4])[None, :]-overlap, 1e-12)
            records.extend(detection_rows(fid, g, difficulty, p, ann['score'], iou3d(p, g, overlap), bev,
                                           [0,-40,-3,70.4,40,1]))
            if (index+1)%1000==0:
                print(mode,index+1,flush=True)
        actual = detection_summary(records)
        with (root/'evaluation'/(mode+'_summary.csv')).open(encoding='utf-8-sig') as f:
            expected = list(csv.DictReader(f))
        for a, e in zip(actual, expected):
            for k in ('gt', 'matched', 'missed'):
                assert a[k] == int(e[k]), (mode,k,a,e)
            for k in ('xy_mae','xy_p90','z_mae','z_p90'):
                if a[k] is not None:
                    assert abs(a[k]-float(e[k])) < 1e-5, (mode,k,a,e)
        all_records[mode] = records
        check[mode] = dict(frames=len(annos), non_z_changed_frames=non_z_changed,
                           score_changed_frames=score_changed, prediction_count_changed_frames=count_changed,
                           summary_counts_exact=True, summary_error_tolerance_m=1e-5)
    for left, right, filename in [('original','vehicle','vehicle_paired'),('original','ground','ground_paired'),
                                  ('original','shuffled','shuffled_paired'),('vehicle','ground','vehicle_vs_ground_paired')]:
        calculated = paired_detection(all_records[left], all_records[right])
        with (root/'evaluation'/(filename+'.csv')).open(encoding='utf-8-sig') as f:
            expected = list(csv.DictReader(f))
        for a,e in zip(calculated,expected):
            for k in ('gt','both','left_only','right_only','neither'):
                assert a[k]==int(e[k]), (filename,k,a,e)
    report = dict(cache_sha256_verified=args.gt_dir is None, frames={k:len(v) for k,v in ids.items()},
                  fallback_gt_directory=str(args.gt_dir) if args.gt_dir else None,
                  finite_cache_arrays=True if args.gt_dir is None else None, original_predictions_equal_export=True,
                  independent_cpu_iou_summary_and_pair_counts_verified=True, prediction_checks=check,
                  limitations=['Official KITTI AP not independently recomputed locally',
                               'PyTorch checkpoints not executed locally',
                               'Original raw point cloud and ground-mask provenance not independently regenerated'])
    (out/'audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
