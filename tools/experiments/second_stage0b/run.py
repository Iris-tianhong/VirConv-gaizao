"""Stage 0B. Run from the VirConv root with python -m."""
import argparse
import csv
import hashlib
import pickle
from pathlib import Path

import numpy as np
import torch
import yaml
from easydict import EasyDict

from pcdet.datasets.kitti.kitti_dataset import KittiDataset
from ..second_stage0 import run as stage0
from .geometry import ALIASES, FRACTION, GROUPS, LIMITS, SIGMA, prepare, select, variants


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--ckpt', type=Path, default=Path('pretrained/second_7862.pth'))
    parser.add_argument('--groups', nargs='+', choices=GROUPS + tuple(ALIASES), default=GROUPS)
    parser.add_argument('--seed', type=int, default=1024)
    parser.add_argument('--max-frames', type=int)
    args = parser.parse_args()
    if args.max_frames is not None and args.max_frames < 1:
        parser.error('--max-frames must be positive')
    groups = list(dict.fromkeys(ALIASES.get(g, g) for g in args.groups))
    if args.out.exists():
        parser.error('Use a new output directory')
    if not torch.cuda.is_available():
        raise RuntimeError('Run in the VirConv CUDA environment')

    config = Path(stage0.__file__).with_name('second.yaml')
    cfg = EasyDict(yaml.safe_load(config.read_text(encoding='utf-8-sig')))
    ds = KittiDataset(cfg.DATA_CONFIG, cfg.CLASS_NAMES, training=False, root_path=args.data_root)
    ids = [i['point_cloud']['lidar_idx'] for i in ds.kitti_infos]
    if ids != ds.sample_id_list or len(ids) != 3769 or len(set(ids)) != 3769:
        raise ValueError('Expected matching 3769-frame KITTI validation split')
    if not np.array_equal(ds.point_cloud_range, LIMITS):
        raise ValueError('Stage 0 point cloud range changed')
    model, audit = stage0.load_frozen(cfg.MODEL, ds, args.ckpt)
    infos = ds.kitti_infos[:args.max_frames]
    full = len(infos) == len(ids)
    args.out.mkdir(parents=True)
    summary = dict(status='running', frames=len(infos), full_val=full, checkpoint=audit,
                   seed=args.seed, numpy_version=np.__version__, requested=groups, aliases=ALIASES, sigma_m=SIGMA,
                   fractions=FRACTION, partial_scans={}, groups={}, forwards=0)
    stage0.save(args.out / 'summary.json', summary)
    results = {g: [] for g in groups}
    slices = {g: {} for g in groups}
    totals = {g: dict(added=0, clipped=0, changed_frames=0) for g in groups}
    moments = {g: np.zeros(3) for g in groups}
    ref_count = 0
    print('Groups:', *groups, flush=True)
    with (args.out / 'points.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['frame', 'rings', 'E0', 'E1', 'E2_added'] +
                        [g + tag for g in groups for tag in ('_added', '_clipped')])
        for i, info in enumerate(infos, 1):
            fid, cal, shape, n, cars, mod, pts, base, ground = prepare(ds, info)
            if n != 64:
                summary['partial_scans'][fid] = n
            masks, owner, counts = select(pts, base, ground, cars)
            n_base, n_far = int(base.sum()), int((owner >= 0).sum())
            ref_count += n_far
            row = [fid, n, len(pts), n_base, n_far]
            # Inputs often coincide when a frame has no distant Car.
            cache = {}
            for group, data, clipped, delta in variants(pts, masks, owner, cal, fid, args.seed, groups):
                added = len(data) - n_base
                row.extend([added, clipped])
                totals[group]['added'] += added
                totals[group]['clipped'] += clipped
                totals[group]['changed_frames'] += int(added > 0)
                moments[group] += [len(delta), delta.sum(), delta @ delta]
                key = hashlib.sha256(data).digest()
                if key not in cache:
                    cache[key] = stage0.predict(ds, model, fid, cal, shape, data)
                    summary['forwards'] += 1
                pred = cache[key]
                results[group].append(pred)
                stage0.diagnostics(pred, cars, counts, mod, slices[group])
            writer.writerow(row)
            if i == 1 or i % 100 == 0 or i == len(infos):
                print(f"{i}/{len(infos)} frame={fid} forwards={summary['forwards']}", flush=True)
                stream.flush()
    summary['E2_added'] = ref_count
    for g, preds in results.items():
        with (args.out / (g + '.pkl')).open('wb') as f:
            pickle.dump(preds, f)

    with (args.out / 'comparison.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['group', 'added', 'clipped', '3d_moderate_R40',
                         'recall_20_40', 'recall_far', 'recall_far_0',
                         'recall_far_1_5', 'recall_far_6_20', 'recall_far_21_plus'])
        for g, preds in results.items():
            stats = totals[g]
            stats['predictions'] = sum(len(x['score']) for x in preds)
            stats['diagnostics'] = stage0.summarize(slices[g])
            n, total, squared = moments[g]
            if n:
                stats['z_mean_m_before_clip'] = total/n
                stats['z_rmse_m_before_clip'] = np.sqrt(squared/n)
            if full:
                report, metrics = ds.evaluation(preds, ['Car'])
                (args.out / (g + '.txt')).write_text(report, encoding='utf-8')
                stats['metrics'] = metrics
            ap = stats.get('metrics', {}).get('Car_3d/moderate_R40')
            keys = ['range/20-40', 'far'] + ['far/points/' + b for b in ('0', '1-5', '6-20', '21+')]
            recalls = [stats['diagnostics'].get('moderate/' + k, {}).get('recall') for k in keys]
            writer.writerow([g, stats['added'], stats['clipped'], ap] + recalls)
            f.flush()
            print(g, 'Car 3D Moderate R40', ap, 'far recall', recalls[1], flush=True)
            summary['groups'][g] = stats
            stage0.save(args.out / 'summary.json', summary)
            del results[g]
    summary['status'] = 'complete'
    stage0.save(args.out / 'summary.json', summary)


if __name__ == '__main__':
    main()
