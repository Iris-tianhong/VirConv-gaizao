"""Compare sampling on exported original XYZ bundles; export viewer traces."""
import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import scipy

from .benchmark_sampling import benchmark
from .virtual_point_filter import original_bin_budget, occupied_count
from .run_virtual_point_filter import write_csv, preview


def inside_box(xyz, box):
    delta = xyz - box[:3]
    c, s = np.cos(box[6]), np.sin(box[6])
    local = np.column_stack((c*delta[:, 0]+s*delta[:, 1],
                             -s*delta[:, 0]+c*delta[:, 1], delta[:, 2]))
    return (np.abs(local) <= box[3:6]/2).all(axis=1)


def run(args):
    if args.repeats < 1 or args.warmups < 0:
        raise ValueError('Invalid benchmark repeat counts')
    output = args.output_dir
    if output.exists() and any(output.iterdir()):
        raise ValueError('Use a new or empty output directory')
    if len(set(args.frames)) != len(args.frames):
        raise ValueError('Duplicate frames')
    for frame in args.frames:
        if len(frame) != 6 or not frame.isdigit():
            raise ValueError('Expected six-digit frame IDs')
        for filename in ['metadata.json', 'virtual_points.npy', 'lidar_points.npy', 'gt_boxes.npy']:
            if not (args.bundle_root/frame/filename).is_file():
                raise FileNotFoundError(str(args.bundle_root/frame/filename))
    output.mkdir(parents=True, exist_ok=True)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config.update(status='running', python=sys.version, numpy=np.__version__, scipy=scipy.__version__,
                  platform=platform.platform(), processor=platform.processor(),
                  timing_scope='CPU binning + independent tree construction/queries + selection; excludes I/O, crop, GT, plotting',
                  source='original exported XYZ; no intensity/RGB reconstruction',
                  point_range=[0, -40, -3, 70.4, 40, 1], voxel_size=[0.05]*3)
    config_path = output/'config.json'
    config_path.write_text(json.dumps(config, indent=2), encoding='utf-8')
    all_samples, all_timings, all_objects, all_frames = [], [], [], []
    bounds = np.array(config['point_range'])
    labels = {'random': 'v12 随机采样', 'density': 'v12 虚拟点密度', 'weighted': 'v12 密度加真实点支持'}
    for frame in args.frames:
        folder = args.bundle_root/frame
        meta = json.loads((folder/'metadata.json').read_text(encoding='utf-8'))
        if str(meta['frame_id']) != frame or meta.get('coordinate_frame') != 'raw_lidar' or meta.get('synthetic'):
            raise ValueError('Expected real raw_lidar bundle for ' + frame)
        virtual = np.load(str(folder/'virtual_points.npy'), allow_pickle=False)[:, :3]
        real = np.load(str(folder/'lidar_points.npy'), allow_pickle=False)[:, :3]
        if not np.isfinite(virtual).all() or not np.isfinite(real).all():
            raise ValueError('Non-finite XYZ')
        original = np.asarray(meta['virtual_original_ids'], dtype=np.int64)
        if original.shape != (len(virtual),) or len(np.unique(original)) != len(original):
            raise ValueError('Invalid original IDs')
        def crop(xyz):
            return ((xyz >= bounds[:3]) & (xyz < bounds[3:])).all(axis=1)
        vids, rids = np.flatnonzero(crop(virtual)), np.flatnonzero(crop(real))
        v, r = virtual[vids], real[rids]
        seed = int.from_bytes(hashlib.sha256('{}:{}'.format(args.seed, frame).encode()).digest()[:4], 'little')
        print('{}: {} virtual, {} real; warming up and timing...'.format(frame, len(v), len(r)), flush=True)
        masks, samples, timings = benchmark(v, r, seed, args.radius, args.real_weight,
                                            repeats=args.repeats, warmups=args.warmups)
        all_samples.extend([dict(frame=frame, **row) for row in samples])
        all_timings.extend([dict(frame=frame, **row) for row in timings])
        bin_ids, quotas = original_bin_budget(v[:, 0])
        boxes = np.load(str(folder/'gt_boxes.npy'), allow_pickle=False)
        if boxes.shape != (len(meta['object_ids']), 7) or len(meta['names']) != len(boxes):
            raise ValueError('Invalid GT metadata')
        trace_dir = output/'viewer_traces'/frame
        trace_dir.mkdir(parents=True)
        payload = dict(virtual_xyz=v, real_xyz=r, raw_virtual_ids=vids, original_mm_ids=original[vids],
                       raw_real_ids=rids, bin_ids=bin_ids, quotas=quotas)
        for index, (name, keep) in enumerate(masks.items()):
            if not np.array_equal(np.bincount(bin_ids[keep], minlength=len(quotas)), quotas):
                raise RuntimeError('Quota mismatch')
            payload['keep_'+name] = keep
            trace_meta = dict(frame_id=frame, entity='point', layer=labels[name], branch=name,
                              coordinate_frame='raw_lidar', training=False, raw_id_mapping=True,
                              source='v12 offline bundle sampling, NOT detector capture',
                              alignment_method='direct indexing into original bundle')
            np.savez_compressed(str(trace_dir/('input_points_{:02d}_{}.npz'.format(index, name))),
                                metadata=np.array(json.dumps(trace_meta, ensure_ascii=False)),
                                input_points=v, output_points=v[keep], kept_input_ids=np.flatnonzero(keep),
                                raw_virtual_ids=vids, original_mm_ids=original[vids])
            all_frames.append(dict(frame=frame, strategy=name, virtual_in_range=len(v), real_in_range=len(r),
                                   selected_virtual=int(keep.sum()),
                                   virtual_occupied_voxels=occupied_count(v[keep], bounds[:3], np.array([.05]*3)),
                                   fused_occupied_voxels=occupied_count(np.concatenate((r, v[keep])), bounds[:3], np.array([.05]*3))))
            for oid, cls, box in zip(meta['object_ids'], meta['names'], boxes):
                inside = inside_box(v, box)
                before, after = int(inside.sum()), int(np.count_nonzero(inside & keep))
                all_objects.append(dict(frame=frame, label_row=oid, class_name=cls,
                                        distance_m=float(np.linalg.norm(box[:2])), strategy=name,
                                        real_in_gt=int(inside_box(r, box).sum()), virtual_in_gt_before=before,
                                        virtual_in_gt_after=after, retention=after/float(before) if before else None))
        np.savez_compressed(str(output/(frame+'_selection.npz')), **payload)
        if args.plots:
            xyz = np.concatenate((v, r))
            preview(output/(frame+'_bev.png'), xyz, np.arange(len(v)), np.arange(len(v), len(xyz)), masks, seed)
        print('{} median ms: {}'.format(frame, ', '.join('{}={:.2f}'.format(row['strategy'], row['median_ms'])
                                                       for row in timings)), flush=True)
        for filename, rows in [('timing_samples.csv', all_samples), ('timing_summary.csv', all_timings),
                               ('per_object.csv', all_objects), ('per_frame.csv', all_frames)]:
            write_csv(output/filename, rows)
    config['status'] = 'complete'
    config_path.write_text(json.dumps(config, indent=2), encoding='utf-8')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle-root', type=Path, required=True)
    p.add_argument('--frames', nargs='+', required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--radius', type=float, default=0.6)
    p.add_argument('--real-weight', type=float, default=3.)
    p.add_argument('--seed', type=int, default=1024)
    p.add_argument('--repeats', type=int, default=5)
    p.add_argument('--warmups', type=int, default=1)
    p.add_argument('--plots', action='store_true')
    run(p.parse_args())
