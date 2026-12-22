"""Stage 1: held-out camera-Z diagnostics and matched XYZI detection."""
import argparse
import csv
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import torch
import yaml
from easydict import EasyDict

from pcdet.datasets.kitti.kitti_dataset import KittiDataset
from ..second_stage0 import run as stage0
from ..second_stage0b.geometry import LIMITS, prepare
from .cache import sha256
from .geometry import PROTOCOL, compare_frame, depth_metrics

GROUPS = ('B0', 'P1', 'O1', 'P2', 'O2', 'P3', 'O3')


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--ckpt', type=Path, default=Path('pretrained/second_7862.pth'))
    p.add_argument('--max-frames', type=int)
    p.add_argument('--depth-only', action='store_true')
    args = p.parse_args()
    if args.out.exists() or (args.max_frames is not None and args.max_frames < 1):
        p.error('Use a new output path and positive frame count')
    meta = json.loads((args.cache / 'manifest.json').read_text())
    if (meta['protocol'] != PROTOCOL or meta['root'] != str(args.data_root.resolve())
            or meta['split_sha256'] != sha256(args.data_root / 'ImageSets/val.txt')):
        raise ValueError('Expected a matching PENet 16-beam cache')
    cfg = EasyDict(yaml.safe_load(Path(stage0.__file__).with_name('second.yaml').read_text(encoding='utf-8-sig')))
    ds = KittiDataset(cfg.DATA_CONFIG, cfg.CLASS_NAMES, training=False, root_path=args.data_root)
    ids = [i['point_cloud']['lidar_idx'] for i in ds.kitti_infos]
    if ids != ds.sample_id_list or len(ids) != 3769 or len(set(ids)) != len(ids):
        raise ValueError('Expected matching 3769-frame validation split')
    if not np.array_equal(ds.point_cloud_range, LIMITS):
        raise ValueError('Unexpected SECOND range')
    infos = ds.kitti_infos[:args.max_frames]
    for fid in ids[:len(infos)]:
        if not (args.cache / (fid + '.npy')).is_file():
            raise FileNotFoundError('Run the 16-beam cache step first. Missing ' + fid)
    groups = () if args.depth_only else GROUPS
    audit = None
    if groups:
        model, audit = stage0.load_frozen(cfg.MODEL, ds, args.ckpt)
    args.out.mkdir(parents=True)
    full = len(infos) == len(ids)
    summary = dict(status='running', frames=len(infos), full_val=full, cache=meta,
                   checkpoint=audit, groups={}, partial_scans={}, forwards=0)
    output = args.out / 'summary.json'
    stage0.save(output, summary)
    results = {g: [] for g in groups}
    slices = {g: {} for g in groups}
    totals = {g: np.zeros(5, dtype=np.int64) for g in GROUPS}
    error_sets = {b: [] for b in ('scene', 'mid', 'far', 'both')}
    objects = []
    fields = ('targets', 'visible', 'valid', 'clipped', 'added')
    with (args.out / 'points.csv').open('w', newline='') as stream, (
            args.out / 'instances.csv').open('w', newline='') as cars_file:
        writer = csv.writer(stream)
        writer.writerow(['frame', 'rings', 'base'] + [g+'_'+k for g in GROUPS[1:] for k in fields])
        car_writer = csv.writer(cars_file)
        car_writer.writerow(['frame', 'car_index', 'distance_m', 'input_points', 'targets',
                             'visible', 'valid', 'mean_signed_error_m', 'residual_rms_m'])
        for i, info in enumerate(infos, 1):
            fid, cal, shape, n, cars, mod, pts, base, ground = prepare(ds, info)
            pred = np.load(str(args.cache / (fid + '.npy')), allow_pickle=False)
            if pred.dtype != np.float32 or not (pred > 0).any():
                raise ValueError('Invalid depth at ' + fid)
            clouds, counts, log, errors, instances = compare_frame(
                cal, shape, ds.get_lidar(fid), pts, base, ground, cars, pred)
            if n != 64:
                summary['partial_scans'][fid] = n
            for key, (total, vis, err) in errors.items():
                error_sets[key].append((total, vis, err.astype(np.float32)))
            objects.extend(instances)
            car_writer.writerows((fid,) + row for row in instances)
            writer.writerow([fid, n, int(base.sum())] + [x for g in GROUPS[1:] for x in log[g]])
            for g in GROUPS:
                totals[g] += log[g]
            memo = {}
            for g in groups:
                data = clouds[g]
                if data.dtype != np.float32 or data.shape[1] != 4:
                    raise ValueError('Expected float32 XYZI')
                key = hashlib.sha256(data).digest()
                if key not in memo:
                    memo[key] = stage0.predict(ds, model, fid, cal, shape, data)
                    summary['forwards'] += 1
                results[g].append(memo[key])
                stage0.diagnostics(memo[key], cars, counts, mod, slices[g])
            if i == 1 or i % 100 == 0 or i == len(infos):
                print(f"{i}/{len(infos)} {fid} P3 added={totals['P3'][-1]}", flush=True)
                stream.flush()
                cars_file.flush()

    for g, preds in results.items():
        with (args.out / (g + '.pkl')).open('wb') as f:
            pickle.dump(preds, f)
    depth = {}
    for band in list(error_sets):
        subset = {'scene': None, 'mid': [x for x in objects if x[1] < 40],
                  'far': [x for x in objects if x[1] >= 40], 'both': objects}[band]
        depth[band] = depth_metrics(error_sets.pop(band), subset)
    summary['depth'] = depth
    summary['counts'] = {g: dict(zip(fields, row.tolist())) for g, row in totals.items()}
    stage0.save(output, summary)
    stage0.save(args.out / 'depth.json', depth)
    if groups:
        with (args.out / 'comparison.csv').open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['group', 'added', 'clipped', '3d_moderate_R40', 'recall_20_40',
                             'recall_far', 'far_0', 'far_1_5', 'far_6_20', 'far_21_plus'])
            for g in groups:
                preds = results.pop(g)
                diag = stage0.summarize(slices[g])
                stats = dict(diagnostics=diag, predictions=sum(len(x['score']) for x in preds))
                if full:
                    report, metrics = ds.evaluation(preds, ['Car'])
                    (args.out / (g + '.txt')).write_text(report, encoding='utf-8')
                    stats['metrics'] = metrics
                ap = stats.get('metrics', {}).get('Car_3d/moderate_R40')
                keys = ['range/20-40', 'far'] + ['far/points/'+k for k in ('0', '1-5', '6-20', '21+')]
                recalls = [diag.get('moderate/'+k, {}).get('recall') for k in keys]
                writer.writerow([g, totals[g][-1], totals[g][-2], ap] + recalls)
                f.flush()
                print(g, 'AP_R40', ap, 'far recall', recalls[1], flush=True)
                summary['groups'][g] = stats
                stage0.save(output, summary)
    summary['status'] = 'complete'
    stage0.save(output, summary)
    print('Saved', args.out, flush=True)


if __name__ == '__main__':
    main()
