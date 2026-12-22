"""Export auditable per-proposal V6-P1 data for one frozen StVD seed."""

import argparse
import json
import pickle
import random
import time
from pathlib import Path

import numpy as np

from .run_v6_quick_oracle import (
    assert_prediction_equivalence, boxes_iou3d_gpu_safe, build_info_index,
    frame_id_from_batch, gt_metadata, paired_iou_vectors, variant_batch,
    valid_gt_boxes, sha256_file,
)
from .v6_component_soft_oracle import replace_component
from .v6_quick_oracle import fixed_match, validate_alignment, write_json
from .v6_xy_predictability import (
    FEATURE_NAMES, build_features, build_policy_targets, verify_frame_split,
)


HASH_PATHS = (
    'pcdet/models/roi_heads/ted_head.py',
    'tools/experiments/v6_quick_oracle.py',
    'tools/experiments/run_v6_quick_oracle.py',
    'tools/experiments/v6_component_soft_oracle.py',
    'tools/experiments/v6_xy_predictability.py',
    'tools/experiments/export_v6_xy_predictability.py',
)


def source_hashes(args):
    paths = [args.ckpt, args.cfg_file, *HASH_PATHS]
    return {Path(path).as_posix(): sha256_file(path) for path in paths}


def parse_args():
    parser = argparse.ArgumentParser(description='Export V6-P1 proposal dataset')
    parser.add_argument('--cfg_file', default='tools/cfgs/models/kitti/VirConv-T.yaml')
    parser.add_argument(
        '--ckpt',
        default='output/cfgs/models/kitti/VirConv-T/default/ckpt/checkpoint_epoch_60.pth',
    )
    parser.add_argument('--seed', type=int, required=True, choices=(1024, 2048))
    parser.add_argument('--split_file', required=True)
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--max_samples', type=int, default=0)
    parser.add_argument('--match_iou', type=float, default=.6)
    parser.add_argument('--output_dir', required=True)
    args = parser.parse_args()
    if args.batch_size != 1 or args.workers != 0 or args.match_iou != .6:
        raise ValueError('V6-P1 freezes batch_size=1, workers=0, match_iou=0.6')
    if args.max_samples < 0:
        raise ValueError('--max_samples must be nonnegative')
    return args


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    split = json.loads(Path(args.split_file).read_text(encoding='utf-8'))
    verify_frame_split(split)
    write_json(output_dir / 'arguments.json', vars(args))
    write_json(output_dir / 'split.json', split)
    initial_hashes = source_hashes(args)
    write_json(output_dir / 'source_hashes.json', {'before': initial_hashes})

    from pcdet.config import cfg, cfg_from_yaml_file
    from pcdet.datasets import build_dataloader
    from pcdet.models import build_network, load_data_to_gpu
    from pcdet.ops.iou3d_nms import iou3d_nms_utils
    from pcdet.utils import common_utils
    import torch

    logger = common_utils.create_logger(output_dir / 'run.log', rank=0)
    start = time.time()
    try:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        cfg_from_yaml_file(args.cfg_file, cfg)
        dataset, dataloader, _ = build_dataloader(
            dataset_cfg=cfg.DATA_CONFIG,
            class_names=cfg.CLASS_NAMES,
            batch_size=1,
            dist=False,
            workers=0,
            logger=logger,
            training=False,
        )
        if args.max_samples == 0 and len(dataset) != 3769:
            raise ValueError(f'full V6-P1 export requires 3769 frames, found {len(dataset)}')
        limit = len(dataset) if args.max_samples == 0 else min(args.max_samples, len(dataset))
        model = build_network(
            model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=dataset)
        model.load_params_from_file(filename=args.ckpt, logger=logger, to_cpu=False)
        model.cuda()
        model.eval()
        model.roi_head.v6q_export_enabled = True
        info_index = build_info_index(dataset)

        stores = {
            'frame_id': [], 'proposal_id': [], 'valid': [], 'matched': [],
            'gt_index': [], 'features': [], 'route_label': [], 'gain': [],
            'boxes_f': [], 'boxes_p': [], 'boxes_pxy': [], 'initial_rois': [],
            'scores_f_raw': [], 'scores_f_inference': [],
            'proposal_scores': [], 'iou_f': [], 'iou_pxy': [],
            'difficulty': [], 'distance': [],
        }
        original_annotations = []
        score_normalization_flags = set()
        for batch_index, batch_dict in enumerate(dataloader):
            if batch_index >= limit:
                break
            load_data_to_gpu(batch_dict)
            with torch.no_grad():
                pred_original, _, returned = model(batch_dict)
                payload = returned['v6q_payload']
                frame_id = frame_id_from_batch(returned)
                boxes_f = payload['boxes_f'][0].detach().cpu().numpy()
                boxes_p = payload['boxes_p'][0].detach().cpu().numpy()
                proposal_ids = payload['proposal_ids'][0].detach().cpu().numpy()
                initial_rois_np = payload['initial_rois'][0].detach().cpu().numpy()
                validate_alignment(
                    proposal_ids, proposal_ids.copy(), boxes_f, boxes_p)
                if boxes_f.shape[1] != 7:
                    raise ValueError(f'{frame_id}: V6-P1 requires decoded Nx7 boxes')
                valid = (
                    np.isfinite(initial_rois_np[:, :7]).all(axis=1)
                    & (initial_rois_np[:, 3:6] > 0).all(axis=1)
                )
                gt_boxes = valid_gt_boxes(returned)
                proposal_matrix = boxes_iou3d_gpu_safe(
                    payload['initial_rois'][0, :, :7],
                    gt_boxes,
                    iou3d_nms_utils.boxes_iou3d_gpu,
                )
                fixed = fixed_match(
                    proposal_matrix.detach().cpu().numpy(), args.match_iou)
                if np.any(fixed.matched_mask & ~valid):
                    raise ValueError(f'{frame_id}: invalid proposal matched a GT')
                boxes_pxy = replace_component(boxes_f, boxes_p, 'xy')
                candidate_tensor = torch.from_numpy(
                    np.concatenate([boxes_f, boxes_pxy], axis=0)
                ).to(payload['boxes_f'])
                candidate_matrix = boxes_iou3d_gpu_safe(
                    candidate_tensor[:, :7],
                    gt_boxes,
                    iou3d_nms_utils.boxes_iou3d_gpu,
                ).detach().cpu().numpy()
                count = len(boxes_f)
                _, iou_f = paired_iou_vectors(
                    candidate_matrix[:count], candidate_matrix[:count], fixed.gt_index)
                _, iou_pxy = paired_iou_vectors(
                    candidate_matrix[count:], candidate_matrix[count:], fixed.gt_index)
                gain = np.full(count, np.nan, dtype=np.float64)
                gain[fixed.matched_mask] = (
                    iou_pxy[fixed.matched_mask] - iou_f[fixed.matched_mask])
                route_label, gain = build_policy_targets(
                    valid, fixed.matched_mask, gain)

                scores_f_raw = payload['scores_f'][0].detach().cpu().numpy().reshape(-1)
                scores_f_inference = (
                    payload['scores_f_inference'][0].detach().cpu().numpy().reshape(-1))
                score_normalization_flags.add(
                    bool(payload['scores_f_were_normalized']))
                proposal_scores = (
                    payload['initial_proposal_scores'][0].detach().cpu().numpy().reshape(-1))
                features = build_features(
                    boxes_f, boxes_p, scores_f_inference, proposal_scores)
                if not np.isfinite(features[valid]).all():
                    raise ValueError(f'{frame_id}: valid proposal feature is non-finite')
                pred_ff, _ = model.post_processing(
                    variant_batch(returned, payload['boxes_f'], payload['scores_f']))
                assert_prediction_equivalence(pred_original, pred_ff, frame_id)
                original_annotations.extend(dataset.generate_prediction_dicts(
                    returned, pred_original, dataset.class_names, output_path=None))

            difficulties, distances = gt_metadata(
                dataset, info_index, frame_id, gt_boxes)
            proposal_difficulty = np.full(count, -1, dtype=np.int64)
            proposal_distance = np.full(count, np.nan, dtype=np.float64)
            matched_rows = np.flatnonzero(fixed.matched_mask)
            matched_gt = fixed.gt_index[matched_rows]
            proposal_difficulty[matched_rows] = difficulties[matched_gt]
            proposal_distance[matched_rows] = distances[matched_gt]

            stores['frame_id'].append(frame_id)
            stores['proposal_id'].append(proposal_ids)
            stores['valid'].append(valid)
            stores['matched'].append(fixed.matched_mask)
            stores['gt_index'].append(fixed.gt_index)
            stores['features'].append(features)
            stores['route_label'].append(route_label)
            stores['gain'].append(gain)
            stores['boxes_f'].append(boxes_f)
            stores['boxes_p'].append(boxes_p)
            stores['boxes_pxy'].append(boxes_pxy)
            stores['initial_rois'].append(initial_rois_np[:, :7])
            stores['scores_f_raw'].append(scores_f_raw)
            stores['scores_f_inference'].append(scores_f_inference)
            stores['proposal_scores'].append(proposal_scores)
            stores['iou_f'].append(iou_f)
            stores['iou_pxy'].append(iou_pxy)
            stores['difficulty'].append(proposal_difficulty)
            stores['distance'].append(proposal_distance)
            logger.info(
                'V6-P1 export seed=%d %d/%d frame=%s valid=%d matched=%d route_label=%d',
                args.seed, batch_index + 1, limit, frame_id,
                int(valid.sum()), int(fixed.matched_mask.sum()), int(route_label.sum()))

        if len(stores['frame_id']) != limit:
            raise ValueError(f'exported {len(stores["frame_id"])} frames, expected {limit}')
        if len(original_annotations) != limit:
            raise ValueError(
                f'exported {len(original_annotations)} original annotations, expected {limit}')
        if len(score_normalization_flags) != 1:
            raise ValueError('Fusion score normalization semantics changed across frames')
        arrays = {'frame_id': np.asarray(stores.pop('frame_id'))}
        arrays.update({name: np.stack(values, axis=0) for name, values in stores.items()})
        arrays['feature_names'] = np.asarray(FEATURE_NAMES)
        arrays['seed'] = np.asarray(args.seed)
        arrays['split_sha256'] = np.asarray(split['sha256'])
        arrays['fusion_scores_were_normalized'] = np.asarray(
            score_normalization_flags.pop())
        np.savez_compressed(output_dir / 'proposals.npz', **arrays)
        with (output_dir / 'original_annotations.pkl').open('wb') as stream:
            pickle.dump(original_annotations, stream)
        final_hashes = source_hashes(args)
        if final_hashes != initial_hashes:
            raise ValueError('source/config/checkpoint hash changed during export')
        write_json(
            output_dir / 'source_hashes.json',
            {'before': initial_hashes, 'after': final_hashes},
        )
        summary = {
            'status': 'complete',
            'seed': args.seed,
            'scene_count': limit,
            'proposal_count': int(arrays['valid'].size),
            'valid_count': int(arrays['valid'].sum()),
            'matched_positive_count': int(arrays['matched'].sum()),
            'route_positive_count': int(arrays['route_label'].sum()),
            'original_annotation_count': len(original_annotations),
            'feature_names': list(FEATURE_NAMES),
            'split_sha256': split['sha256'],
            'runtime_seconds': time.time() - start,
            'scientific_scope': (
                'full_export' if args.max_samples == 0 else 'smoke_only'),
        }
        write_json(output_dir / 'summary.json', summary)
        logger.info('V6-P1 export completed: %s', json.dumps(summary))
    except Exception as error:
        write_json(output_dir / 'summary.json', {
            'status': 'invalid',
            'seed': args.seed,
            'failure_reason': f'{type(error).__name__}: {error}',
            'runtime_seconds': time.time() - start,
        })
        logger.exception('V6-P1 export invalid')
        raise


if __name__ == '__main__':
    main()
