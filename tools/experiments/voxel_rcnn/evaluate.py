"""Single-GPU Voxel R-CNN (Car) validation from the VirConv root."""
import argparse
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np
import torch

from .checkpoint import DEFAULT, SHA256, load_checked

VAL_COUNT = 3769
REFERENCE_R11 = 84.54


def check_split(ids, infos):
    frame_ids = [x['point_cloud']['lidar_idx'] for x in infos]
    if ids != frame_ids or len(frame_ids) != VAL_COUNT or len(set(frame_ids)) != VAL_COUNT:
        raise ValueError('Expected 3769 unique frame IDs matching ImageSets/val.txt in order')
    if any('annos' not in x or x['image']['image_idx'] != fid for fid, x in zip(ids, infos)):
        raise ValueError('Missing val annotations or mismatched image frame IDs')
    return hashlib.sha256('\n'.join(ids).encode('ascii')).hexdigest()


def parse_ap(report, metrics):
    """Only the strict IoU=0.70 Car block. The evaluator's dict omits R11."""
    lines = [line.strip() for line in report.splitlines()]
    results = {}
    for key, label in [('R11', 'AP'), ('R40', 'AP_R40')]:
        start = lines.index(f'Car {label}@0.70, 0.70, 0.70:')
        row = next(line for line in lines[start + 1:start + 4] if line.startswith('3d '))
        values = [float(x) for x in row.split(':')[1].split(',')]
        if len(values) != 3 or not all(0 <= v <= 100 for v in values):
            raise ValueError('Invalid AP row ' + row)
        results[key] = dict(zip(('easy', 'moderate', 'hard'), values))
    for difficulty, value in results['R40'].items():
        if not np.isclose(metrics['Car_3d/' + difficulty + '_R40'], value, rtol=0, atol=0.000051):
            raise ValueError('R40 differs from KITTI evaluator dictionary')
    results['reference_moderate_R11'] = REFERENCE_R11
    results['delta_moderate_R11_pp'] = round(results['R11']['moderate'] - REFERENCE_R11, 4)
    return results


def project(fid, pred, calib, shape):
    from pcdet.utils import box_utils

    boxes = pred['pred_boxes'].cpu().numpy()
    scores = pred['pred_scores'].cpu().numpy()
    labels = pred['pred_labels'].cpu().numpy()
    n = len(scores)
    if (boxes.shape != (n, 7) or not (labels == 1).all() or 'WBF' in pred
            or not np.isfinite(boxes).all() or not ((scores >= 0.3) & (scores <= 1)).all()):
        raise ValueError('Unexpected Car prediction on frame ' + fid)
    # No VirConv small-box height adjustment.
    cam = box_utils.boxes3d_lidar_to_kitti_camera(boxes, calib)
    bbox = (box_utils.boxes3d_kitti_camera_to_imageboxes(cam, calib, image_shape=shape)
            if n else np.empty((0, 4)))
    if not np.isfinite(bbox).all() or not np.isfinite(cam).all():
        raise ValueError('Invalid projection on frame ' + fid)
    return dict(frame_id=fid, name=np.full(n, 'Car'), score=scores, boxes_lidar=boxes,
                bbox=bbox, location=cam[:, :3], dimensions=cam[:, 3:6], rotation_y=cam[:, 6],
                alpha=-np.arctan2(-boxes[:, 1], boxes[:, 0]) + cam[:, 6],
                truncated=np.zeros(n), occluded=np.zeros(n))


@torch.no_grad()
def infer(dataset, model, count, capture=None):
    from pcdet.models import load_data_to_gpu

    results = []
    total = 0
    for i, info in enumerate(dataset.kitti_infos[:count], 1):
        fid = info['point_cloud']['lidar_idx']
        shape = info['image']['image_shape']
        calib = dataset.get_calib(fid)
        points = dataset.get_lidar(fid)
        fov = dataset.get_fov_flag(calib.lidar_to_rect(points[:, :3]), shape, calib)
        # GT never enters the network. The native processor does range masking and voxelization.
        sample = dataset.prepare_data(dict(frame_id=fid, points=points[fov], calib=calib))
        batch = dataset.collate_batch([sample])
        load_data_to_gpu(batch)
        preds, _, features = model(batch)
        if i == 1:
            anchors = model.dense_head.forward_ret_dict['cls_preds'].shape
            rois = features['rois'].shape
            if tuple(anchors) != (1, 200, 176, 2) or tuple(rois) != (1, 100, 7):
                raise ValueError(f'Unexpected full anchor grid or RoIs: {anchors}, {rois}')
            print(f'First frame: points={int(fov.sum())} voxels={len(sample["voxels"])} '
                  f'anchor logits={tuple(anchors)} rois={tuple(rois)}', flush=True)
        result = project(fid, preds[0], calib, shape)
        if capture is not None:
            capture(fid, features, result)
        del features, batch, preds
        results.append(result)
        total += len(result['score'])
        if i == 1 or i % 100 == 0 or i == count:
            print(f'{i}/{count} frame={fid} detections={total}', flush=True)
    if not total:
        raise RuntimeError('No detections in this run')
    return results


def save_summary(path, summary):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n', encoding='utf8')
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--ckpt', type=Path, default=DEFAULT)
    parser.add_argument('--out', type=Path, required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--max-frames', type=int, help='Short check only, no AP')
    group.add_argument('--eval-only', action='store_true', help='Reuse saved full predictions from this run')
    args = parser.parse_args()
    if args.max_frames is not None and not 1 <= args.max_frames < VAL_COUNT:
        parser.error('Use 1..3768 for a check or omit --max-frames for full val')
    if not torch.cuda.is_available():
        raise RuntimeError('Use the VirConv CUDA environment (including for KITTI rotated IoU)')
    from pcdet.datasets.kitti.kitti_dataset import KittiDataset
    from .model import CarVoxelRCNN, read_config

    cfg = read_config()
    ds = KittiDataset(cfg.DATA_CONFIG, cfg.CLASS_NAMES, training=False, root_path=args.data_root)
    ids = ds.sample_id_list
    split_hash = check_split(ids, ds.kitti_infos)
    print('KITTI val:', len(ids), 'frames, IDs SHA256', split_hash, flush=True)
    summary_path = args.out / 'summary.json'
    pred_path = args.out / 'predictions.pkl'
    if args.eval_only:
        summary = json.loads(summary_path.read_text(encoding='utf8'))
        if (summary['frames'] != VAL_COUNT or summary['val_ids_sha256'] != split_hash
                or summary['checkpoint']['sha256'] != SHA256 or not summary['checkpoint']['strict']):
            raise ValueError('Incompatible prediction run')
        with pred_path.open('rb') as stream:
            results = pickle.load(stream)
    else:
        count = args.max_frames or VAL_COUNT
        args.out.mkdir(parents=True, exist_ok=False)
        model = CarVoxelRCNN(cfg.MODEL, len(cfg.CLASS_NAMES), ds)
        audit = load_checked(model, args.ckpt)
        print('Strict load OK', audit, flush=True)
        summary = dict(status='running', frames=count, batch_size=1, val_ids_sha256=split_hash,
                       checkpoint=audit, torch=str(torch.__version__), gpu=torch.cuda.get_device_name(0))
        save_summary(summary_path, summary)
        results = infer(ds, model.cuda().eval(), count)
        summary['detections'] = sum(len(r['score']) for r in results)
        with pred_path.open('xb') as stream:
            pickle.dump(results, stream, protocol=4)
        if args.max_frames:
            summary['status'] = 'smoke_ok'
            save_summary(summary_path, summary)
            print('Smoke OK. No AP on a subset.', args.out)
            return
        summary['status'] = 'predictions_saved'
        save_summary(summary_path, summary)
        print('Predictions saved. Evaluating KITTI Car...', flush=True)
        del model
        torch.cuda.empty_cache()

    if [r['frame_id'] for r in results] != ids or not any(len(r['score']) for r in results):
        raise ValueError('Incomplete, empty or out-of-order predictions')
    report, metrics = ds.evaluation(results, ['Car'])
    (args.out / 'metrics.txt').write_text(report, encoding='utf8')
    ap = parse_ap(report, metrics)
    summary.update(status='complete', car_3d_iou_070=ap)
    save_summary(summary_path, summary)
    print(report)
    print(f"Car 3D Moderate IoU=0.70: R11={ap['R11']['moderate']:.4f} "
          f"R40={ap['R40']['moderate']:.4f} "
          f"R11 vs {REFERENCE_R11:.2f}: {ap['delta_moderate_R11_pp']:+.4f} pp", flush=True)


if __name__ == '__main__':
    main()
