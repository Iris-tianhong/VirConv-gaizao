"""Run the frozen V6-Quick P/F localization Oracle on KITTI validation."""

import argparse
import copy
import csv
import datetime
import hashlib
import json
import pickle
import random
import time
from pathlib import Path

import numpy as np

from .v6_quick_oracle import (
    DETECTION_COLUMNS,
    SLICE_ORDER,
    decide_v6q,
    detection_rows,
    empty_sufficient,
    finalize_sufficient,
    fixed_match,
    matching_summary,
    merge_sufficient,
    render_report,
    select_oracle_boxes,
    slice_sufficient,
    validate_alignment,
    validate_equivalence,
    write_json,
)


DEFAULT_ROOT = Path('output/20260829_条件增益路由快速上限验证_v06q')
HASH_PATHS = (
    'pcdet/models/roi_heads/ted_head.py',
    'tools/experiments/v6_quick_oracle.py',
    'tools/experiments/run_v6_quick_oracle.py',
)


def parse_args():
    parser = argparse.ArgumentParser(description='V6-Quick P/F Whole-box Oracle')
    parser.add_argument('--cfg_file', default='tools/cfgs/models/kitti/VirConv-T.yaml')
    parser.add_argument('--ckpt', default='output/cfgs/models/kitti/VirConv-T/default/ckpt/checkpoint_epoch_60.pth')
    parser.add_argument('--seed', type=int, default=1024)
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--max_samples', type=int, default=0)
    parser.add_argument('--match_iou', type=float, default=0.6)
    parser.add_argument('--output_dir')
    parser.add_argument('--save_to_file', action='store_true')
    args = parser.parse_args()
    validate_args(args)
    return args


def validate_args(args):
    if args.batch_size != 1:
        raise ValueError('V6-Q requires --batch_size 1 for proposal/GT auditability')
    if args.workers != 0:
        raise ValueError('V6-Q requires --workers 0 for deterministic StVD screening')
    if args.max_samples < 0:
        raise ValueError('--max_samples must be zero or positive')
    if args.match_iou != 0.6:
        raise ValueError('V6-Q freezes --match_iou at 0.6')


def variant_batch(batch_dict, boxes, scores):
    variant = dict(batch_dict)
    variant['batch_box_preds'] = boxes
    variant['batch_cls_preds'] = scores
    return variant


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def source_hashes(args):
    paths = [args.ckpt, args.cfg_file, *HASH_PATHS]
    return {str(Path(path).as_posix()): sha256_file(path) for path in paths}


def frame_id_from_batch(batch_dict):
    value = batch_dict['frame_id'][0]
    if isinstance(value, bytes):
        value = value.decode('utf-8')
    return str(value)


def valid_gt_boxes(batch_dict):
    gt = batch_dict['gt_boxes'][0]
    valid = gt.abs().sum(dim=1) > 0
    return gt[valid, :7]


def build_info_index(dataset):
    return {str(info['point_cloud']['lidar_idx']): info for info in dataset.kitti_infos}


def filtered_info_gt(annos, class_names):
    names = np.asarray(annos['name'])
    difficulty = np.asarray(annos['difficulty'], dtype=np.int64)
    object_mask = np.asarray(annos['index']) >= 0
    object_names = names[object_mask]
    object_difficulty = difficulty[object_mask]
    object_boxes = np.asarray(annos['gt_boxes_lidar'], dtype=np.float32)
    if len(object_names) != len(object_boxes):
        raise ValueError('KITTI info object rows do not align with gt_boxes_lidar')
    class_mask = np.array([name in class_names for name in object_names], dtype=bool)
    return object_boxes[class_mask, :7], object_difficulty[class_mask]


def align_gt_metadata(info_boxes, difficulties, batch_boxes):
    """Map the range-filtered batch GT subset back to immutable KITTI info rows."""
    info_boxes = np.asarray(info_boxes, dtype=np.float32)
    difficulties = np.asarray(difficulties, dtype=np.int64)
    batch_boxes = np.asarray(batch_boxes, dtype=np.float32)
    if info_boxes.ndim != 2 or info_boxes.shape[1] != 7:
        raise ValueError('KITTI info GT boxes must have shape Nx7')
    if batch_boxes.ndim != 2 or batch_boxes.shape[1] != 7:
        raise ValueError('batch GT boxes must have shape Mx7')
    if difficulties.shape != (len(info_boxes),):
        raise ValueError('KITTI difficulty metadata does not align with info GT boxes')
    if len(batch_boxes) == 0:
        return difficulties[:0].copy(), np.zeros(0, dtype=np.float64)

    unused = np.ones(len(info_boxes), dtype=bool)
    matched_indices = []
    for batch_box in batch_boxes:
        linear_tolerance = 1e-3 + 1e-4 * np.abs(batch_box[:6])
        linear_match = np.all(np.abs(info_boxes[:, :6] - batch_box[:6]) <= linear_tolerance, axis=1)
        yaw_error = np.abs(np.arctan2(
            np.sin(info_boxes[:, 6] - batch_box[6]),
            np.cos(info_boxes[:, 6] - batch_box[6]),
        ))
        candidates = np.flatnonzero(unused & linear_match & (yaw_error < 1e-3))
        if len(candidates) != 1:
            raise ValueError(
                f'batch GT cannot be mapped uniquely to KITTI info metadata: candidates={len(candidates)}'
            )
        index = int(candidates[0])
        unused[index] = False
        matched_indices.append(index)

    matched_indices = np.asarray(matched_indices, dtype=np.int64)
    distances = np.linalg.norm(info_boxes[matched_indices, :2], axis=1)
    return difficulties[matched_indices], distances


def gt_metadata(dataset, info_index, frame_id, batch_gt_boxes):
    info = info_index[frame_id]
    annos = info['annos']
    info_boxes, difficulties = filtered_info_gt(annos, dataset.class_names)
    batch_boxes = batch_gt_boxes.detach().cpu().numpy()
    try:
        return align_gt_metadata(info_boxes, difficulties, batch_boxes)
    except ValueError as error:
        raise ValueError(f'{frame_id}: {error}') from error


def boxes_iou3d_gpu_safe(boxes_a, boxes_b, iou_function):
    """Avoid launching OpenPCDet's CUDA overlap kernel with a zero-sized grid."""
    if boxes_a.ndim != 2 or boxes_b.ndim != 2:
        raise ValueError('3D IoU inputs must be two-dimensional tensors')
    if boxes_a.shape[1] != 7 or boxes_b.shape[1] != 7:
        raise ValueError('3D IoU inputs must have shape Nx7 and Mx7')
    if boxes_a.shape[0] == 0 or boxes_b.shape[0] == 0:
        return boxes_a.new_zeros((boxes_a.shape[0], boxes_b.shape[0]))
    return iou_function(boxes_a, boxes_b)


def paired_iou_vectors(iou_f_matrix, iou_p_matrix, gt_index):
    count = len(gt_index)
    iou_f = np.zeros(count, dtype=np.float64)
    iou_p = np.zeros(count, dtype=np.float64)
    matched = gt_index >= 0
    if matched.any():
        rows = np.flatnonzero(matched)
        cols = gt_index[matched]
        iou_f[matched] = iou_f_matrix[rows, cols]
        iou_p[matched] = iou_p_matrix[rows, cols]
    return iou_f, iou_p


def assert_prediction_equivalence(original, reconstructed, frame_id):
    if len(original) != len(reconstructed):
        raise ValueError(f'{frame_id}: Original/F-F batch prediction count differs')
    import torch
    for left, right in zip(original, reconstructed):
        if not torch.allclose(left['pred_boxes'], right['pred_boxes'], atol=1e-6, rtol=1e-6):
            raise ValueError(f'{frame_id}: Original/F-F pred_boxes mismatch')
        if not torch.allclose(left['pred_scores'], right['pred_scores'], atol=1e-7, rtol=1e-6):
            raise ValueError(f'{frame_id}: Original/F-F pred_scores mismatch')
        if not torch.equal(left['pred_labels'], right['pred_labels']):
            raise ValueError(f'{frame_id}: Original/F-F pred_labels mismatch')


def evaluate_annotations(dataset, annotations, processed_indices):
    from pcdet.datasets.kitti.kitti_object_eval_python import eval as kitti_eval
    gt_annos = [copy.deepcopy(dataset.kitti_infos[index]['annos']) for index in processed_indices]
    return kitti_eval.get_official_eval_result(gt_annos, copy.deepcopy(annotations), dataset.class_names)


def write_csv(path, fieldnames, rows):
    with Path(path).open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_variant_results(output_dir, name, annotations, result_string, result_dict):
    directory = output_dir / name
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / 'result.pkl').open('wb') as stream:
        pickle.dump(annotations, stream)
    (directory / 'result.txt').write_text(result_string, encoding='utf-8')
    write_json(directory / 'result.json', {key: float(value) for key, value in result_dict.items()})


def main():
    args = parse_args()
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        stamp = datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
        output_dir = DEFAULT_ROOT / f'run_seed{args.seed}_{stamp}'
    output_dir.mkdir(parents=True, exist_ok=False)
    write_json(output_dir / 'arguments.json', vars(args))
    initial_hashes = source_hashes(args)
    write_json(output_dir / 'source_hashes.json', {'before': initial_hashes})

    from pcdet.config import cfg, cfg_from_yaml_file
    from pcdet.datasets import build_dataloader
    from pcdet.models import build_network, load_data_to_gpu
    from pcdet.ops.iou3d_nms import iou3d_nms_utils
    from pcdet.utils import common_utils
    import torch

    logger = common_utils.create_logger(output_dir / 'run.log', rank=0)
    summary = {'status': 'invalid', 'failure_reason': 'run did not complete'}
    start_time = time.time()
    try:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        cfg_from_yaml_file(args.cfg_file, cfg)
        dataset, dataloader, _ = build_dataloader(
            dataset_cfg=cfg.DATA_CONFIG,
            class_names=cfg.CLASS_NAMES,
            batch_size=args.batch_size,
            dist=False,
            workers=args.workers,
            logger=logger,
            training=False,
        )
        if args.max_samples == 0 and len(dataset) != 3769:
            raise ValueError(f'full V6-Q requires 3769 KITTI val scenes, found {len(dataset)}')
        limit = len(dataset) if args.max_samples == 0 else min(args.max_samples, len(dataset))
        model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=dataset)
        model.load_params_from_file(filename=args.ckpt, logger=logger, to_cpu=False)
        model.cuda()
        model.eval()
        model.roi_head.v6q_export_enabled = True
        detector = model
        info_index = build_info_index(dataset)
        info_position = {
            str(info['point_cloud']['lidar_idx']): index for index, info in enumerate(dataset.kitti_infos)
        }

        annotations = {name: [] for name in ('original', 'f_f', 'f_p', 'oracle')}
        processed_indices = []
        aggregate_slices = {name: empty_sufficient() for name in SLICE_ORDER}
        match_totals = {
            'all_proposal_count': 0,
            'matched_positive_proposal_count': 0,
            'all_gt_count': 0,
            'matched_unique_gt_count': 0,
        }
        frame_path = output_dir / 'frame_diagnostics.jsonl'
        with frame_path.open('w', encoding='utf-8') as frame_stream:
            for batch_index, batch_dict in enumerate(dataloader):
                if batch_index >= limit:
                    break
                load_data_to_gpu(batch_dict)
                with torch.no_grad():
                    pred_original, _, returned = model(batch_dict)
                    payload = returned['v6q_payload']
                    frame_id = frame_id_from_batch(returned)
                    proposal_ids = payload['proposal_ids'][0].detach().cpu().numpy()
                    boxes_f_np = payload['boxes_f'][0].detach().cpu().numpy()
                    boxes_p_np = payload['boxes_p'][0].detach().cpu().numpy()
                    validate_alignment(proposal_ids, proposal_ids.copy(), boxes_f_np, boxes_p_np)
                    gt_boxes = valid_gt_boxes(returned)
                    initial_rois = payload['initial_rois'][0]
                    proposal_matrix = boxes_iou3d_gpu_safe(
                        initial_rois[:, :7], gt_boxes, iou3d_nms_utils.boxes_iou3d_gpu)
                    fixed = fixed_match(proposal_matrix.detach().cpu().numpy(), args.match_iou)
                    f_matrix = boxes_iou3d_gpu_safe(
                        payload['boxes_f'][0, :, :7], gt_boxes,
                        iou3d_nms_utils.boxes_iou3d_gpu)
                    p_matrix = boxes_iou3d_gpu_safe(
                        payload['boxes_p'][0, :, :7], gt_boxes,
                        iou3d_nms_utils.boxes_iou3d_gpu)
                    iou_f, iou_p = paired_iou_vectors(
                        f_matrix.detach().cpu().numpy(), p_matrix.detach().cpu().numpy(), fixed.gt_index)
                    oracle_np, _ = select_oracle_boxes(
                        boxes_f_np, boxes_p_np, fixed.gt_index, iou_f, iou_p)
                    oracle_boxes = torch.from_numpy(oracle_np).to(payload['boxes_f']).unsqueeze(0)
                    pred_ff, _ = detector.post_processing(
                        variant_batch(returned, payload['boxes_f'], payload['scores_f']))
                    pred_fp, _ = detector.post_processing(
                        variant_batch(returned, payload['boxes_p'], payload['scores_f']))
                    pred_oracle, _ = detector.post_processing(
                        variant_batch(returned, oracle_boxes, payload['scores_f']))
                    assert_prediction_equivalence(pred_original, pred_ff, frame_id)

                difficulties, distances = gt_metadata(dataset, info_index, frame_id, gt_boxes)
                matched = fixed.matched_mask
                matched_gt = fixed.gt_index[matched]
                frame_slices = slice_sufficient(
                    iou_f[matched], iou_p[matched],
                    difficulties[matched_gt], distances[matched_gt])
                for slice_name in SLICE_ORDER:
                    aggregate_slices[slice_name] = merge_sufficient(
                        aggregate_slices[slice_name], frame_slices[slice_name])
                frame_matching = matching_summary(
                    len(proposal_ids), int(matched.sum()), len(gt_boxes), matched_gt)
                for key in match_totals:
                    match_totals[key] += frame_matching[key]
                frame_record = {
                    'frame_id': frame_id,
                    'matching': frame_matching,
                    'slices': {name: finalize_sufficient(value) for name, value in frame_slices.items()},
                    'equivalence_passed': True,
                }
                frame_stream.write(json.dumps(frame_record, ensure_ascii=False) + '\n')
                frame_stream.flush()

                variant_predictions = {
                    'original': pred_original,
                    'f_f': pred_ff,
                    'f_p': pred_fp,
                    'oracle': pred_oracle,
                }
                for name, predictions in variant_predictions.items():
                    annotations[name].extend(dataset.generate_prediction_dicts(
                        returned, predictions, dataset.class_names,
                        output_path=None,
                    ))
                processed_indices.append(info_position[frame_id])
                logger.info('V6-Q %d/%d frame=%s matched=%d/%d',
                            batch_index + 1, limit, frame_id, int(matched.sum()), len(proposal_ids))

        if len(processed_indices) != limit:
            raise ValueError(f'processed {len(processed_indices)} scenes, expected {limit}')
        results = {}
        for name in ('original', 'f_f', 'f_p', 'oracle'):
            result_string, result_dict = evaluate_annotations(dataset, annotations[name], processed_indices)
            results[name] = result_dict
            save_variant_results(output_dir, name, annotations[name], result_string, result_dict)
            logger.info('%s\n%s', name, result_string)

        equivalence_differences = validate_equivalence(results['original'], results['f_f'])
        rows = detection_rows(results['original'], results['f_f'], results['f_p'], results['oracle'])
        mechanism_rows = []
        for slice_name in SLICE_ORDER:
            mechanism_rows.append({'slice': slice_name, **finalize_sufficient(aggregate_slices[slice_name])})
        if any(row['n_down_0_7'] != 0 for row in mechanism_rows):
            raise ValueError('Oracle invariant failed: a mechanism slice has N_down_0.7 != 0')
        matching = {
            **match_totals,
            'matched_proposal_ratio': (
                0.0 if match_totals['all_proposal_count'] == 0 else
                match_totals['matched_positive_proposal_count'] / match_totals['all_proposal_count']
            ),
            'matched_gt_ratio': (
                0.0 if match_totals['all_gt_count'] == 0 else
                match_totals['matched_unique_gt_count'] / match_totals['all_gt_count']
            ),
        }
        delta_ap = rows[-1]['3d_moderate']
        delta_iou = mechanism_rows[0]['delta_iou_oracle']
        if delta_iou is None:
            raise ValueError('no matched positive proposals; V6-Q cannot make a decision')
        decision = decide_v6q(delta_ap, delta_iou)
        final_hashes = source_hashes(args)
        if final_hashes != initial_hashes:
            raise ValueError('frozen input/source hash changed during the run')
        write_json(output_dir / 'source_hashes.json', {'before': initial_hashes, 'after': final_hashes})
        summary = {
            'status': 'complete',
            'candidate_only': True,
            'scene_count': len(processed_indices),
            'seed': args.seed,
            'runtime_seconds': time.time() - start_time,
            'equivalence': {'status': 'passed', 'ap_absolute_differences': equivalence_differences},
            'matching': matching,
            'detection_rows': rows,
            'mechanism_rows': mechanism_rows,
            'decision': decision if args.max_samples == 0 else {
                'outcome': 'smoke_only_no_scientific_decision',
                'delta_ap': delta_ap,
                'delta_iou': delta_iou,
            },
        }
        write_json(output_dir / 'matching_summary.json', matching)
        write_json(output_dir / 'summary.json', summary)
        write_csv(output_dir / 'detection_results.csv', ('method', *DETECTION_COLUMNS), rows)
        write_csv(
            output_dir / 'mechanism_diagnostics.csv',
            ('slice', 'count', 'r_p', 'g_p', 'g_f', 'delta_iou_oracle', 'n_up_0_7', 'n_down_0_7'),
            mechanism_rows,
        )
        (output_dir / 'report.md').write_text(render_report(summary), encoding='utf-8')
        logger.info('V6-Q completed: %s', json.dumps(summary['decision'], ensure_ascii=False))
    except Exception as error:
        summary = {
            'status': 'invalid',
            'failure_reason': f'{type(error).__name__}: {error}',
            'runtime_seconds': time.time() - start_time,
        }
        write_json(output_dir / 'summary.json', summary)
        (output_dir / 'report.md').write_text(render_report(summary), encoding='utf-8')
        logger.exception('V6-Q invalid')
        raise


if __name__ == '__main__':
    main()
