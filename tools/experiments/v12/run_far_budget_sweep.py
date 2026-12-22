"""Fixed x>=48m budget-cap ablation on original visualization bundles."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .virtual_point_filter import original_bin_budget, score_points, select_points, capped_quotas
from .run_bundle_comparison import inside_box
from .run_virtual_point_filter import write_csv


def run(args):
    frames = args.frames
    if not frames or len(set(frames)) != len(frames) or any(len(f) != 6 or not f.isdigit() for f in frames):
        raise ValueError('Use unique six-digit frame IDs')
    output = args.output_dir
    if output.exists() and any(output.iterdir()):
        raise ValueError('Output directory must be empty')
    for frame in frames:
        for name in ['metadata.json', 'virtual_points.npy', 'lidar_points.npy', 'gt_boxes.npy']:
            if not (args.bundle_root/frame/name).is_file():
                raise FileNotFoundError(str(args.bundle_root/frame/name))
    output.mkdir(parents=True, exist_ok=True)
    config = dict(bundle_root=str(args.bundle_root), frames=frames, radius=args.radius,
                  real_weight=args.real_weight, seed=args.seed, far_x=48., alphas=[1., .8, .5],
                  point_range=[0, -40, -3, 70.4, 40, 1], status='running',
                  scoring='shared original pre-discard neighbor counts; no independent method timing',
                  budget='min(original quota, floor(alpha * bucket count)) for buckets 8 and 9; no redistribution')
    config_path = output/'config.json'
    config_path.write_text(json.dumps(config, indent=2), encoding='utf-8')
    bins, objects, totals = [], [], []
    bounds = np.asarray(config['point_range'])
    names = [('random', '随机'), ('density', '密度'), ('weighted', '密度加真实点')]
    for frame in frames:
        folder = args.bundle_root/frame
        meta = json.loads((folder/'metadata.json').read_text(encoding='utf-8'))
        if str(meta['frame_id']) != frame or meta.get('coordinate_frame') != 'raw_lidar' or meta.get('synthetic'):
            raise ValueError('Expected real raw_lidar frame')
        virtual = np.load(str(folder/'virtual_points.npy'), allow_pickle=False)[:, :3]
        real = np.load(str(folder/'lidar_points.npy'), allow_pickle=False)[:, :3]
        original_ids = np.asarray(meta['virtual_original_ids'], dtype=np.int64)
        if (original_ids.shape != (len(virtual),) or len(np.unique(original_ids)) != len(virtual)
                or not np.isfinite(virtual).all() or not np.isfinite(real).all()):
            raise ValueError('Invalid point coordinates or original IDs')
        def crop(xyz):
            return ((xyz >= bounds[:3]) & (xyz < bounds[3:])).all(axis=1)
        vids, rids = np.flatnonzero(crop(virtual)), np.flatnonzero(crop(real))
        v, r = virtual[vids], real[rids]
        ids, original = original_bin_budget(v[:, 0])
        far = v[:, 0] >= 48
        print('{}: scoring {} virtual points ({} far)...'.format(frame, len(v), far.sum()), flush=True)
        nv, nl, weighted = score_points(v, r, args.radius, args.real_weight)
        scores = {'random': None, 'density': nv, 'weighted': weighted}
        seed = int.from_bytes(hashlib.sha256('{}:{}'.format(args.seed, frame).encode()).digest()[:4], 'little')
        boxes = np.load(str(folder/'gt_boxes.npy'), allow_pickle=False)
        if (boxes.shape != (len(meta['object_ids']), 7) or len(meta['names']) != len(boxes)
                or not np.isfinite(boxes).all() or np.any(boxes[:, 3:6] <= 0)):
            raise ValueError('Invalid GT boxes')
        memberships = [inside_box(v, box) for box in boxes]
        in_any_gt = np.zeros(len(v), dtype=np.bool_)
        for inside in memberships:
            in_any_gt |= inside
        payload = dict(virtual_xyz=v, real_xyz=r, raw_virtual_ids=vids, raw_real_ids=rids,
                       original_mm_ids=original_ids[vids], bin_ids=ids, original_quotas=original,
                       virtual_neighbors=nv, real_neighbors=nl, weighted_score=weighted)
        baseline, previous = {}, {}
        for ai, alpha in enumerate(config['alphas']):
            tag = 'a{:03d}'.format(int(round(alpha*100)))
            quotas = capped_quotas(ids, original, alpha)
            payload['quotas_'+tag] = quotas
            trace_dir = output/'viewer_traces'/frame/tag
            trace_dir.mkdir(parents=True)
            for si, (name, label) in enumerate(names):
                keep = select_points(ids, quotas, seed, scores[name])
                if ai == 0:
                    baseline[name] = keep
                if not np.array_equal(keep[~far], baseline[name][~far]):
                    raise RuntimeError('Near points changed')
                if name in previous and np.any(keep & ~previous[name]):
                    raise RuntimeError('Lower budget should produce a nested subset')
                previous[name] = keep
                actual = np.bincount(ids[keep], minlength=10)
                if not np.array_equal(actual, quotas):
                    raise RuntimeError('Quota mismatch')
                payload['keep_'+tag+'_'+name] = keep
                tm = dict(frame_id=frame, entity='point', layer='远处上限{}% / {}'.format(int(alpha*100), label),
                          branch=name, coordinate_frame='raw_lidar', training=False, raw_id_mapping=True,
                          source='v12 far-budget offline ablation, NOT detector capture', far_x=48., alpha=alpha)
                np.savez_compressed(str(trace_dir/('input_points_{:02d}_{}.npz'.format(si, name))),
                                    metadata=np.array(json.dumps(tm, ensure_ascii=False)), input_points=v,
                                    output_points=v[keep], kept_input_ids=np.flatnonzero(keep),
                                    raw_virtual_ids=vids, original_mm_ids=original_ids[vids])
                totals.append(dict(frame=frame, alpha=alpha, strategy=name, virtual_before=len(v),
                                   virtual_after=int(keep.sum()), far_before=int(far.sum()),
                                   far_after=int((far & keep).sum()),
                                   far_in_any_gt_before=int((far & in_any_gt).sum()),
                                   far_in_any_gt_after=int((far & in_any_gt & keep).sum()),
                                   far_outside_gt_after=int((far & ~in_any_gt & keep).sum()), near_unchanged=True))
                for b in range(10):
                    bins.append(dict(frame=frame, alpha=alpha, strategy=name, bin=b,
                                     input_count=int((ids == b).sum()), original_quota=int(original[b]),
                                     capped_quota=int(quotas[b]), selected=int(actual[b])))
                for oid, cls, box, inside in zip(meta['object_ids'], meta['names'], boxes, memberships):
                    before, after = int(inside.sum()), int((inside & keep).sum())
                    far_before, far_after = int((inside & far).sum()), int((inside & far & keep).sum())
                    objects.append(dict(frame=frame, label_row=oid, class_name=cls, center_x=float(box[0]),
                                        distance_m=float(np.linalg.norm(box[:2])), alpha=alpha, strategy=name,
                                        virtual_in_gt_before=before, virtual_in_gt_after=after,
                                        retention=after/float(before) if before else None,
                                        far_virtual_in_gt_before=far_before, far_virtual_in_gt_after=far_after,
                                        far_retention=far_after/float(far_before) if far_before else None,
                                        baseline_in_gt=int((inside & baseline[name]).sum()),
                                        lost_all_virtual=bool(before and not after)))
        np.savez_compressed(str(output/(frame+'_far_sweep.npz')), **payload)
        for filename, rows in [('per_bin.csv', bins), ('per_object.csv', objects), ('per_frame.csv', totals)]:
            write_csv(output/filename, rows)
        print(frame + ': 9 strategy/cap combinations saved; near invariance and nested subsets verified', flush=True)
    config['status'] = 'complete'
    config_path.write_text(json.dumps(config, indent=2), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle-root', type=Path, required=True)
    parser.add_argument('--frames', nargs='+', default=['000001', '000002', '000004', '000006', '000008', '000019'])
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--radius', type=float, default=.6)
    parser.add_argument('--real-weight', type=float, default=3.)
    parser.add_argument('--seed', type=int, default=1024)
    run(parser.parse_args())
