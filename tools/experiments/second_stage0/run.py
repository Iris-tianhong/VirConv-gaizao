"""Frozen SECOND Stage 0. Run from VirConv root with python -m."""
import argparse
import csv
import json
import pickle
from pathlib import Path

import numpy as np
import torch
import yaml
from easydict import EasyDict

from pcdet.datasets.kitti.kitti_dataset import KittiDataset
from pcdet.models import load_data_to_gpu
from pcdet.ops.iou3d_nms.iou3d_nms_utils import boxes_iou3d_gpu
from pcdet.utils import box_utils
from .geometry import scan_rings, split_points
from .model import load_frozen

GROUPS = ('E0', 'E1', 'E2', 'E3', 'E4')


def prepare_frame(dataset, info, need_ground):
    fid = info['point_cloud']['lidar_idx']
    shape = info['image']['image_shape']
    cal = dataset.get_calib(fid)
    raw = dataset.get_lidar(fid)
    rings = scan_rings(raw)
    n = int(rings[-1]) + 1
    limits = dataset.point_cloud_range
    keep = ((raw[:, :3] >= limits[:3]) & (raw[:, :3] < limits[3:])).all(1)
    keep[keep] = dataset.get_fov_flag(cal.lidar_to_rect(raw[keep, :3]), shape, cal)
    ground = np.zeros(len(raw), dtype=bool)
    if need_ground:
        path = dataset.root_split_path / 'ground_patchworkpp' / (fid + '.npz')
        with np.load(str(path), allow_pickle=False) as data:
            ground = data['ground_mask']
        if ground.shape != (len(raw),) or ground.dtype != np.bool_:
            raise ValueError('Ground mask does not match raw scan ' + fid)

    ann = info['annos']
    valid = ann['name'] != 'DontCare'
    names = ann['name'][valid]
    camera = np.column_stack((ann['location'][valid], ann['dimensions'][valid],
                              ann['rotation_y'][valid]))
    boxes = box_utils.boxes3d_kitti_camera_to_lidar(camera, cal)
    points = raw[keep]
    masks, counts = split_points(points, rings[keep], ground[keep], boxes, names, fid)
    car = ann['name'] == 'Car'
    bbox = ann['bbox'][car]
    moderate = ((ann['occluded'][car] <= 1) & (ann['truncated'][car] <= .3)
                & (bbox[:, 3] - bbox[:, 1] > 25))
    return fid, cal, shape, points, masks, n, boxes[names == 'Car'], counts, moderate


def predict(dataset, model, fid, cal, shape, points):
    sample = dataset.prepare_data(dict(points=points, frame_id=fid, calib=cal))
    sample['image_shape'] = shape
    batch = dataset.collate_batch([sample])
    load_data_to_gpu(batch)
    pred = model(batch)[0]
    boxes = pred['pred_boxes'].cpu().numpy()
    scores = pred['pred_scores'].cpu().numpy()
    if not np.isfinite(boxes).all() or not np.isfinite(scores).all():
        raise ValueError('Non-finite prediction ' + fid)
    # Project directly: VirConv's KITTI exporter enlarges boxes shorter than 25 px.
    cam = box_utils.boxes3d_lidar_to_kitti_camera(boxes, cal)
    bbox = (box_utils.boxes3d_kitti_camera_to_imageboxes(cam, cal, image_shape=shape)
            if len(cam) else np.empty((0, 4)))
    return dict(frame_id=fid, name=np.asarray(dataset.class_names)[pred['pred_labels'].cpu().numpy()-1],
                score=scores, boxes_lidar=boxes, bbox=bbox, location=cam[:, :3],
                dimensions=cam[:, 3:6], rotation_y=cam[:, 6],
                alpha=-np.arctan2(-boxes[:, 1], boxes[:, 0]) + cam[:, 6],
                truncated=np.zeros(len(cam)), occluded=np.zeros(len(cam)))


def diagnostics(pred, cars, counts, moderate, groups):
    # Fixed score cutoff, one-to-one greedy matching on all Car GT, then slice.
    if not len(cars):
        return
    select = np.flatnonzero(pred['name'] == 'Car')
    order = select[np.argsort(-pred['score'][select])]
    boxes = pred['boxes_lidar'][order]
    errors = np.full(len(cars), np.nan)
    if len(boxes):
        ious = boxes_iou3d_gpu(torch.as_tensor(boxes, device='cuda', dtype=torch.float32),
                               torch.as_tensor(cars, device='cuda', dtype=torch.float32)).cpu().numpy()
        for box, row in zip(boxes, ious):
            idx = row.argmax()
            if row[idx] >= .7:
                errors[idx] = np.linalg.norm(cars[idx, :3] - box[:3])
                ious[:, idx] = -1
    for car, count, mod, error in zip(cars, counts, moderate, errors):
        distance = np.hypot(*car[:2])
        dist_bin = ('0-20', '20-40', '40-50', '50-70', '70+')[np.searchsorted(
            [20, 40, 50, 70], distance, side='right')]
        pts_bin = '0' if count == 0 else '1-5' if count <= 5 else '6-20' if count <= 20 else '21+'
        keys = ['range/' + dist_bin, 'points/' + pts_bin]
        if distance >= 40:
            keys += ['far', 'far/points/' + pts_bin]
        for prefix in (['all/', 'moderate/'] if mod else ['all/']):
            for key in keys:
                groups.setdefault(prefix + key, []).append(error)


def summarize(groups):
    result = {}
    for name, values in groups.items():
        hit = np.isfinite(values)
        result[name] = dict(gt=len(values), hit=int(hit.sum()), recall=float(hit.mean()),
                            matched_center_mae_m=float(np.nanmean(values)) if hit.any() else None)
    return result


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False, default=float), encoding='utf-8')


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--ckpt', type=Path, default=Path('pretrained/second_7862.pth'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--groups', nargs='+', choices=GROUPS, default=GROUPS)
    p.add_argument('--max-frames', type=int)
    args = p.parse_args()
    if len(set(args.groups)) != len(args.groups):
        p.error('Duplicate groups')
    if args.max_frames is not None and args.max_frames < 1:
        p.error('--max-frames must be positive')
    if not torch.cuda.is_available():
        raise RuntimeError('Use the VirConv CUDA environment')
    cfg = EasyDict(yaml.safe_load(Path(__file__).with_name('second.yaml').read_text(encoding='utf-8-sig')))
    ds = KittiDataset(cfg.DATA_CONFIG, cfg.CLASS_NAMES, training=False, root_path=args.data_root)
    ids = [i['point_cloud']['lidar_idx'] for i in ds.kitti_infos]
    if ids != ds.sample_id_list or len(set(ids)) != 3769 or len(ids) != 3769:
        raise ValueError('Expected 3769 matching KITTI val IDs in val.txt and kitti_infos_val.pkl')
    model, audit = load_frozen(cfg.MODEL, ds, args.ckpt)
    args.out.mkdir(exist_ok=False, parents=True)
    infos = ds.kitti_infos[:args.max_frames]
    full = len(infos) == len(ids)
    results = {g: [] for g in args.groups}
    slices = {g: {} for g in results}
    summary = dict(frames=len(infos), full_val=full, checkpoint=audit, partial_scans={},
                   groups={}, status='running')
    save(args.out / 'summary.json', summary)
    with (args.out / 'points.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['frame', 'rings', 'E0', 'E1', 'E2_added', 'E3_added', 'E4_added'])
        for i, info in enumerate(infos, 1):
            fid, cal, shape, pts, masks, n, cars, counts, mod = prepare_frame(ds, info, any(g in results for g in GROUPS[2:]))
            if n != 64:
                summary['partial_scans'][fid] = n
            base = int(masks['E1'].sum())
            added = [int(masks[g].sum()) - base if g in results else '' for g in GROUPS[2:]]
            writer.writerow([fid, n, len(pts), base] + added)
            for group in results:
                pred = predict(ds, model, fid, cal, shape, pts[masks[group]])
                results[group].append(pred)
                diagnostics(pred, cars, counts, mod, slices[group])
            if i == 1 or i % 100 == 0 or i == len(infos):
                print(f'{i}/{len(infos)} {fid} E1={base} added={added}', flush=True)
                f.flush()

    for group, preds in results.items():
        with (args.out / (group + '.pkl')).open('wb') as f:
            pickle.dump(preds, f)
        stats = dict(predictions=sum(len(t['score']) for t in preds),
                     diagnostics=summarize(slices[group]))
        if full:
            report, metrics = ds.evaluation(preds, ['Car'])
            (args.out / (group + '.txt')).write_text(report, encoding='utf-8')
            stats['metrics'] = metrics
            print(group, 'Car 3D Moderate R40', metrics['Car_3d/moderate_R40'], flush=True)
        summary['groups'][group] = stats
        save(args.out / 'summary.json', summary)
    summary['status'] = 'complete'
    save(args.out / 'summary.json', summary)
    print('Saved', args.out, flush=True)


if __name__ == '__main__':
    main()
