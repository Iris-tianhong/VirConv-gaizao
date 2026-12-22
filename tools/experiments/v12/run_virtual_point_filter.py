"""Run controlled offline virtual-point sampling; no detector modifications."""
import argparse
import csv
import hashlib
import json
import os
import re
import time
from pathlib import Path

import numpy as np

from .virtual_point_filter import (validate_points, original_bin_budget, score_points,
                                   select_points, reference_conflicts, occupied_count,
                                   gt_membership)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--kitti-root', type=Path, required=True)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--frames', nargs='+')
    group.add_argument('--frame-list', type=Path)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--radius', type=float, default=0.6)
    p.add_argument('--real-weight', type=float, default=3.)
    p.add_argument('--discard-rate', type=float, default=0.8)
    p.add_argument('--seed', type=int, default=1024)
    p.add_argument('--bin-num', type=int, default=10)
    p.add_argument('--max-distance', type=float, default=60.)
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--point-range', type=float, nargs=6, default=[0, -40, -3, 70.4, 40, 1])
    p.add_argument('--voxel-size', type=float, nargs=3, default=[0.05, 0.05, 0.05])
    p.add_argument('--with-gt', action='store_true')
    p.add_argument('--plots', action='store_true')
    p.add_argument('--reference-dir', type=Path, help='Optional explicitly vetted per-frame depth references')
    p.add_argument('--depth-threshold', type=float, default=1.)
    return p.parse_args()


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def preview(path, points, virtual_ids, real_ids, masks, seed):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rng = np.random.RandomState(seed)
    # Identical display subset in every panel; saved NPZ always contains ALL rows.
    shown = np.sort(rng.choice(len(virtual_ids), min(30000, len(virtual_ids)), replace=False))
    real = points[real_ids[:30000], :3]
    virtual = points[virtual_ids[shown], :3]
    fig, axes = plt.subplots(1, len(masks), figsize=(5 * len(masks), 5), squeeze=False)
    for ax, (name, keep) in zip(axes[0], masks.items()):
        selected = keep[shown]
        ax.scatter(virtual[~selected, 0], virtual[~selected, 1], s=0.3, c='red', alpha=0.4)
        ax.scatter(virtual[selected, 0], virtual[selected, 1], s=0.4, c='green')
        ax.scatter(real[:, 0], real[:, 1], s=0.3, c='blue')
        ax.set_title('{}: {}/{}'.format(name, keep.sum(), len(keep)))
        ax.set_xlabel('LiDAR x (m)'); ax.set_ylabel('LiDAR y (m)')
        ax.set_aspect('equal')
    fig.suptitle('BEV: real=blue, retained=green, discarded=red; display subsampled')
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(str(path), dpi=160)
    plt.close(fig)


def run(args):
    bounds = np.asarray(args.point_range)
    voxel = np.asarray(args.voxel_size)
    if (not np.isfinite(bounds).all() or np.any(bounds[3:] <= bounds[:3]) or bounds[0] < 0 or
            not np.isfinite(voxel).all() or np.any(voxel <= 0)):
        raise ValueError('Invalid point range or voxel size')
    frames = args.frames if args.frames else args.frame_list.read_text(encoding='utf-8').split()
    if not frames or len(set(frames)) != len(frames) or any(not re.match(r'^\d{6}$', f) for f in frames):
        raise ValueError('Use unique six-digit KITTI frame IDs')
    root = Path(os.path.realpath(str(args.kitti_root)))
    base = root / 'training'
    output = Path(os.path.realpath(str(args.output_dir)))
    # A fresh directory prevents mixing stale output or overwriting dataset files.
    if output == root or root in output.parents:
        raise ValueError('Output must be outside the KITTI input tree')
    if output.exists() and any(output.iterdir()):
        raise ValueError('Output directory must be new or empty')
    for frame in frames:
        required = [base / 'velodyne_depth' / (frame + '.npy')]
        if args.with_gt:
            required += [base / 'label_2' / (frame + '.txt'), base / 'calib' / (frame + '.txt')]
        if args.reference_dir:
            required += [args.reference_dir / (frame + '.npz')]
        for path in required:
            if not path.is_file():
                raise FileNotFoundError(str(path))
    output.mkdir(parents=True, exist_ok=True)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config['resolved_frames'] = frames
    config['status'] = 'running'
    (output / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    bins, objects, summaries = [], [], []
    for frame in frames:
        start = time.perf_counter()
        source = base / 'velodyne_depth' / (frame + '.npy')
        points = np.load(str(source), allow_pickle=False)
        validate_points(points)
        valid = ((points[:, :3] >= bounds[:3]) & (points[:, :3] < bounds[3:])).all(axis=1)
        vids = np.flatnonzero(valid & (points[:, -1] == 1))
        rids = np.flatnonzero(valid & (points[:, -1] == 2))
        vxyz, rxyz = points[vids, :3], points[rids, :3]
        bin_ids, quotas = original_bin_budget(vxyz[:, 0], args.discard_rate, args.bin_num, args.max_distance)
        seed = int.from_bytes(hashlib.sha256('{}:{}'.format(args.seed, frame).encode()).digest()[:4], 'little')
        t = time.perf_counter()
        random_mask = select_points(bin_ids, quotas, seed)
        random_seconds = time.perf_counter() - t
        t = time.perf_counter()
        nv, nl, weighted = score_points(vxyz, rxyz, args.radius, args.real_weight, args.batch_size)
        score_seconds = time.perf_counter() - t
        t = time.perf_counter()
        masks = {'random': random_mask,
                 'density': select_points(bin_ids, quotas, seed, nv),
                 'weighted': select_points(bin_ids, quotas, seed, weighted)}
        residual = np.full(len(vids), np.nan)
        conflict = np.zeros(len(vids), dtype=np.bool_)
        if args.reference_dir:
            residual, conflict = reference_conflicts(args.reference_dir / (frame + '.npz'), points, vids,
                                                      args.depth_threshold)
            masks['depth'] = select_points(bin_ids, quotas, seed, weighted, conflict)
        selection_seconds = time.perf_counter() - t
        payload = dict(source_points=points, in_range=valid, virtual_ids=vids, real_ids=rids,
                       bin_ids=bin_ids, quotas=quotas, virtual_neighbors=nv, real_neighbors=nl,
                       weighted_score=weighted, depth_residual=residual, depth_conflict=conflict)
        for name, keep in masks.items():
            payload['keep_' + name] = keep
            payload['selected_ids_' + name] = np.sort(np.concatenate((rids, vids[keep])))
            for b, quota in enumerate(quotas):
                in_bin = bin_ids == b
                count = int(np.count_nonzero(keep & in_bin))
                if count != quota:
                    raise RuntimeError('Quota invariant failed')
                bins.append(dict(frame=frame, strategy=name, bin=b, input_count=int(in_bin.sum()),
                                 quota=int(quota), selected=count,
                                 mean_virtual_neighbors=float(nv[in_bin].mean()) if in_bin.any() else None,
                                 mean_real_neighbors=float(nl[in_bin].mean()) if in_bin.any() else None))
            summaries.append(dict(frame=frame, strategy=name, original_rows=len(points),
                                  outside_range=int((~valid).sum()), real_in_range=len(rids),
                                  virtual_in_range=len(vids), selected_virtual=int(keep.sum()),
                                  virtual_occupied_voxels=occupied_count(vxyz[keep], bounds[:3], voxel),
                                  fused_occupied_voxels=occupied_count(np.concatenate((rxyz, vxyz[keep])), bounds[:3], voxel),
                                  conflicts_selected=int(np.count_nonzero(conflict & keep)),
                                  random_seconds=random_seconds, shared_scoring_seconds=score_seconds,
                                  all_ranked_selection_seconds=selection_seconds))
        if args.with_gt:
            for row, cls, distance, inside in gt_membership(points[:, :3], base / 'label_2' / (frame + '.txt'),
                                                          base / 'calib' / (frame + '.txt')):
                for name, keep in masks.items():
                    before = int(inside[vids].sum())
                    after = int(inside[vids[keep]].sum())
                    objects.append(dict(frame=frame, label_row=row, class_name=cls, distance_m=distance,
                                        strategy=name, real_in_gt=int(inside[rids].sum()),
                                        virtual_in_gt_before=before, virtual_in_gt_after=after,
                                        retention=after / float(before) if before else None))
        np.savez_compressed(str(output / (frame + '.npz')), **payload)
        if args.plots:
            preview(output / (frame + '_bev.png'), points, vids, rids, masks, seed)
        print('{}: virtual {} -> {}, scoring {:.3f}s, total {:.3f}s'.format(
            frame, len(vids), int(quotas.sum()), score_seconds, time.perf_counter() - start), flush=True)
    write_csv(output / 'per_bin.csv', bins)
    write_csv(output / 'per_frame.csv', summaries)
    write_csv(output / 'per_object.csv', objects)
    config['status'] = 'complete'
    (output / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')


if __name__ == '__main__':
    run(parse_args())
