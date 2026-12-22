"""Run one frozen V6-CS seed over KITTI validation in a single model pass."""

import argparse
import datetime
import json
import random
import time
from pathlib import Path

import numpy as np

from .run_v6_quick_oracle import (
    assert_prediction_equivalence, boxes_iou3d_gpu_safe, build_info_index,
    evaluate_annotations, frame_id_from_batch, gt_metadata, paired_iou_vectors,
    save_variant_results, sha256_file, variant_batch, valid_gt_boxes, write_csv,
)
from .v6_component_soft_oracle import (
    ALPHAS, COMPONENT_NAMES, ORACLE_NAMES, alpha_sufficient,
    empty_alpha_sufficient, empty_oracle_sufficient, finalize_alpha_sufficient,
    finalize_oracle_sufficient, interpolate_physical_boxes,
    merge_alpha_sufficient, merge_oracle_sufficient, oracle_sufficient,
    replace_component, representative_proposal_indices, select_soft_boxes,
    slice_masks,
)
from .v6_quick_oracle import (
    DETECTION_COLUMNS, SLICE_ORDER, extract_detection_row, fixed_match,
    matching_summary, select_oracle_boxes, validate_alignment,
    validate_equivalence, write_json,
)


DEFAULT_ROOT = Path('output/20260829_组件与软路由上限验证_v06cs')
VARIANT_ORDER = (
    'original', 'f_f', 'f_p', 'xy', 'vertical', 'lw', 'yaw',
    'whole_hard', 'whole_soft',
)
DISPLAY_NAMES = {
    'original': 'Original VirConv-T',
    'f_f': 'V6 F/F',
    'f_p': 'F/P',
    'xy': 'XY Oracle',
    'vertical': 'Vertical Oracle',
    'lw': 'LW Oracle',
    'yaw': 'Yaw Oracle',
    'whole_hard': 'Whole-box Hard Oracle',
    'whole_soft': 'Whole-box Soft Oracle',
}
HASH_PATHS = (
    'pcdet/models/roi_heads/ted_head.py',
    'tools/experiments/v6_quick_oracle.py',
    'tools/experiments/run_v6_quick_oracle.py',
    'tools/experiments/v6_component_soft_oracle.py',
    'tools/experiments/run_v6_component_soft_oracle.py',
)


def parse_args():
    parser = argparse.ArgumentParser(description='V6-CS Component/Hard/Soft Oracle')
    parser.add_argument('--cfg_file', default='tools/cfgs/models/kitti/VirConv-T.yaml')
    parser.add_argument(
        '--ckpt',
        default='output/cfgs/models/kitti/VirConv-T/default/ckpt/checkpoint_epoch_60.pth',
    )
    parser.add_argument('--seed', type=int, required=True, choices=(1024, 2048))
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--max_samples', type=int, default=0)
    parser.add_argument('--match_iou', type=float, default=.6)
    parser.add_argument('--output_dir')
    args = parser.parse_args()
    validate_args(args)
    return args


def validate_args(args):
    if args.seed not in (1024, 2048):
        raise ValueError('V6-CS freezes formal seeds at 1024 and 2048')
    if args.batch_size != 1:
        raise ValueError('V6-CS requires --batch_size 1')
    if args.workers != 0:
        raise ValueError('V6-CS requires --workers 0')
    if args.max_samples < 0:
        raise ValueError('--max_samples must be zero or positive')
    if args.match_iou != .6:
        raise ValueError('V6-CS freezes --match_iou at 0.6')


def source_hashes(args):
    paths = [args.ckpt, args.cfg_file, *HASH_PATHS]
    return {Path(path).as_posix(): sha256_file(path) for path in paths}


def empty_diagnostic_store():
    return {
        oracle: {slice_name: empty_oracle_sufficient() for slice_name in SLICE_ORDER}
        for oracle in ORACLE_NAMES
    }


def merge_frame_diagnostics(store, oracle_ious, iou_f, masks):
    for oracle in ORACLE_NAMES:
        for slice_name, mask in masks.items():
            store[oracle][slice_name] = merge_oracle_sufficient(
                store[oracle][slice_name],
                oracle_sufficient(iou_f[mask], oracle_ious[oracle][mask]),
            )


def finalized_diagnostic_rows(store):
    return [
        {
            'oracle': oracle,
            'slice': slice_name,
            **finalize_oracle_sufficient(store[oracle][slice_name]),
        }
        for oracle in ORACLE_NAMES
        for slice_name in SLICE_ORDER
    ]


def finalized_alpha_rows(store):
    rows = []
    for slice_name in SLICE_ORDER:
        row = finalize_alpha_sufficient(store[slice_name])
        flat = {
            'slice': slice_name,
            'count': row['count'],
            'r_interior': row['r_interior'],
        }
        for index, alpha in enumerate(ALPHAS):
            label = str(alpha).replace('.', '_')
            flat[f'count_alpha_{label}'] = row['counts'][index]
            flat[f'ratio_alpha_{label}'] = row['ratios'][index]
        rows.append(flat)
    return rows


def detection_rows(results):
    base = extract_detection_row(results['f_f'])
    rows = []
    for name in VARIANT_ORDER:
        values = extract_detection_row(results[name])
        rows.append({
            'variant': name,
            'method': DISPLAY_NAMES[name],
            **values,
            'delta_3d_moderate': values['3d_moderate'] - base['3d_moderate'],
        })
    return rows


def render_seed_report(summary):
    if summary.get('status') != 'complete':
        return (
            '# V6-CS\n\n**INVALID RUN**\n\n'
            + summary.get('failure_reason', 'unknown')
            + '\n'
        )
    lines = [
        '# V6-CS Component and Soft Oracle',
        '',
        f"- Seed: {summary['seed']}",
        f"- Scenes: {summary['scene_count']}",
        f"- Decision scope: {summary['decision']['outcome']}",
        '',
        '## Detection',
        '',
        '| Method | 3D Easy | 3D Mod. | 3D Hard | BEV Mod. | Delta 3D Mod. |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for row in summary['detection_rows']:
        lines.append(
            '| {method} | {3d_easy:.4f} | {3d_moderate:.4f} | {3d_hard:.4f} | '
            '{bev_moderate:.4f} | {delta_3d_moderate:+.4f} |'.format(**row)
        )
    lines += [
        '',
        '## All-slice proposal diagnostics',
        '',
        '| Oracle | Select rate | Selected gain | Delta IoU | N up | N down |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for row in summary['proposal_rows']:
        if row['slice'] != 'All':
            continue
        selection_rate = (
            'NA' if row['selection_rate'] is None else f"{row['selection_rate']:.6f}"
        )
        selected_gain = (
            'NA' if row['mean_selected_gain'] is None
            else f"{row['mean_selected_gain']:.6f}"
        )
        delta_iou = (
            'NA' if row['delta_iou_oracle'] is None
            else f"{row['delta_iou_oracle']:.6f}"
        )
        lines.append(
            f"| {row['oracle']} | {selection_rate} | {selected_gain} | "
            f"{delta_iou} | {row['n_up_0_7']} | {row['n_down_0_7']} |"
        )
    alpha = summary['soft_alpha_all']
    lines += [
        '',
        '## Soft alpha',
        '',
        f"- Interior-alpha ratio: {alpha['r_interior']}",
        f"- Counts [0,.25,.5,.75,1]: {alpha['counts']}",
        '',
    ]
    return '\n'.join(lines)


def batched_candidate_ious(candidate_arrays, gt_boxes, fixed_gt_index, iou_function):
    """Calculate all decoded candidate IoUs in one CUDA overlap call."""
    import torch

    names = tuple(candidate_arrays)
    count = len(next(iter(candidate_arrays.values())))
    if any(len(candidate_arrays[name]) != count for name in names):
        raise ValueError('candidate box counts differ')
    concatenated = torch.cat([candidate_arrays[name] for name in names], dim=0)
    reference = next(iter(candidate_arrays.values()))
    if not hasattr(reference, 'device'):
        raise ValueError('GPU candidate arrays must be tensors')
    matrix = boxes_iou3d_gpu_safe(
        concatenated[:, :7], gt_boxes, iou_function
    ).detach().cpu().numpy()
    paired = {}
    offset = 0
    for name in names:
        chunk = matrix[offset:offset + count]
        _, paired[name] = paired_iou_vectors(chunk, chunk, fixed_gt_index)
        offset += count
    return paired


def main():
    args = parse_args()
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        stamp = datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
        output_dir = DEFAULT_ROOT / f'seed{args.seed}_{stamp}'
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
            raise ValueError(f'full V6-CS requires 3769 scenes, found {len(dataset)}')
        limit = len(dataset) if args.max_samples == 0 else min(args.max_samples, len(dataset))
        model = build_network(
            model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=dataset
        )
        model.load_params_from_file(filename=args.ckpt, logger=logger, to_cpu=False)
        model.cuda()
        model.eval()
        model.roi_head.v6q_export_enabled = True

        info_index = build_info_index(dataset)
        info_position = {
            str(info['point_cloud']['lidar_idx']): index
            for index, info in enumerate(dataset.kitti_infos)
        }
        annotations = {name: [] for name in VARIANT_ORDER}
        processed_indices = []
        proposal_store = empty_diagnostic_store()
        gt_store = empty_diagnostic_store()
        alpha_store = {
            slice_name: empty_alpha_sufficient() for slice_name in SLICE_ORDER
        }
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
                    validate_alignment(
                        proposal_ids, proposal_ids.copy(), boxes_f_np, boxes_p_np
                    )
                    gt_boxes = valid_gt_boxes(returned)
                    initial_rois = payload['initial_rois'][0, :, :7]
                    proposal_matrix = boxes_iou3d_gpu_safe(
                        initial_rois, gt_boxes, iou3d_nms_utils.boxes_iou3d_gpu
                    )
                    fixed = fixed_match(
                        proposal_matrix.detach().cpu().numpy(), args.match_iou
                    )

                    mixed = {
                        name: replace_component(boxes_f_np, boxes_p_np, name)
                        for name in COMPONENT_NAMES
                    }
                    soft_candidates = np.stack([
                        interpolate_physical_boxes(boxes_p_np, boxes_f_np, alpha)
                        for alpha in ALPHAS
                    ], axis=1)
                    candidate_arrays_np = {
                        'f': boxes_f_np,
                        'p': boxes_p_np,
                        **mixed,
                        **{
                            f'alpha_{index}': soft_candidates[:, index]
                            for index in range(len(ALPHAS))
                        },
                    }
                    candidate_arrays = {
                        name: torch.from_numpy(boxes).to(payload['boxes_f'])
                        for name, boxes in candidate_arrays_np.items()
                    }
                    paired = batched_candidate_ious(
                        candidate_arrays, gt_boxes, fixed.gt_index,
                        iou3d_nms_utils.boxes_iou3d_gpu,
                    )
                    iou_f, iou_p = paired['f'], paired['p']

                    selected_np = {}
                    oracle_iou = {}
                    for name in COMPONENT_NAMES:
                        selected_np[name], _ = select_oracle_boxes(
                            boxes_f_np, mixed[name], fixed.gt_index, iou_f, paired[name]
                        )
                        oracle_iou[name] = np.maximum(iou_f, paired[name])
                    selected_np['whole_hard'], _ = select_oracle_boxes(
                        boxes_f_np, boxes_p_np, fixed.gt_index, iou_f, iou_p
                    )
                    oracle_iou['whole_hard'] = np.maximum(iou_f, iou_p)
                    soft_ious = np.stack(
                        [paired[f'alpha_{index}'] for index in range(len(ALPHAS))],
                        axis=1,
                    )
                    (
                        selected_np['whole_soft'],
                        alpha_indices,
                        soft_selected_iou,
                    ) = select_soft_boxes(
                        boxes_f_np, soft_candidates, soft_ious, fixed.gt_index
                    )
                    oracle_iou['whole_soft'] = soft_selected_iou

                    prediction_tensors = {
                        name: torch.from_numpy(boxes)
                        .to(payload['boxes_f'])
                        .unsqueeze(0)
                        for name, boxes in selected_np.items()
                    }
                    pred_ff, _ = model.post_processing(
                        variant_batch(
                            returned, payload['boxes_f'], payload['scores_f']
                        )
                    )
                    pred_fp, _ = model.post_processing(
                        variant_batch(
                            returned, payload['boxes_p'], payload['scores_f']
                        )
                    )
                    oracle_predictions = {
                        name: model.post_processing(
                            variant_batch(returned, boxes, payload['scores_f'])
                        )[0]
                        for name, boxes in prediction_tensors.items()
                    }
                    assert_prediction_equivalence(pred_original, pred_ff, frame_id)

                difficulties, distances = gt_metadata(
                    dataset, info_index, frame_id, gt_boxes
                )
                matched_rows = np.flatnonzero(fixed.matched_mask)
                matched_gt = fixed.gt_index[matched_rows]
                proposal_masks = slice_masks(
                    difficulties[matched_gt], distances[matched_gt]
                )
                proposal_oracle_iou = {
                    name: values[matched_rows] for name, values in oracle_iou.items()
                }
                merge_frame_diagnostics(
                    proposal_store,
                    proposal_oracle_iou,
                    iou_f[matched_rows],
                    proposal_masks,
                )

                representatives = representative_proposal_indices(
                    fixed.gt_index, fixed.proposal_iou, proposal_ids
                )
                representative_gt = fixed.gt_index[representatives]
                gt_masks = slice_masks(
                    difficulties[representative_gt], distances[representative_gt]
                )
                gt_oracle_iou = {
                    name: values[representatives] for name, values in oracle_iou.items()
                }
                merge_frame_diagnostics(
                    gt_store, gt_oracle_iou, iou_f[representatives], gt_masks
                )

                matched_alpha_indices = alpha_indices[matched_rows]
                for slice_name, mask in proposal_masks.items():
                    alpha_store[slice_name] = merge_alpha_sufficient(
                        alpha_store[slice_name],
                        alpha_sufficient(matched_alpha_indices[mask]),
                    )

                frame_matching = matching_summary(
                    len(proposal_ids), len(matched_rows), len(gt_boxes), matched_gt
                )
                for key in match_totals:
                    match_totals[key] += frame_matching[key]
                frame_stream.write(json.dumps({
                    'frame_id': frame_id,
                    'matching': frame_matching,
                    'proposal_all': {
                        name: finalize_oracle_sufficient(
                            oracle_sufficient(
                                iou_f[matched_rows], oracle_iou[name][matched_rows]
                            )
                        )
                        for name in ORACLE_NAMES
                    },
                    'gt_all': {
                        name: finalize_oracle_sufficient(
                            oracle_sufficient(
                                iou_f[representatives],
                                oracle_iou[name][representatives],
                            )
                        )
                        for name in ORACLE_NAMES
                    },
                    'soft_alpha_all': finalize_alpha_sufficient(
                        alpha_sufficient(matched_alpha_indices)
                    ),
                    'equivalence_passed': True,
                }, ensure_ascii=False) + '\n')
                frame_stream.flush()

                predictions = {
                    'original': pred_original,
                    'f_f': pred_ff,
                    'f_p': pred_fp,
                    **oracle_predictions,
                }
                for name in VARIANT_ORDER:
                    annotations[name].extend(dataset.generate_prediction_dicts(
                        returned,
                        predictions[name],
                        dataset.class_names,
                        output_path=None,
                    ))
                processed_indices.append(info_position[frame_id])
                logger.info(
                    'V6-CS seed=%d %d/%d frame=%s matched=%d/%d represented_gt=%d',
                    args.seed,
                    batch_index + 1,
                    limit,
                    frame_id,
                    len(matched_rows),
                    len(proposal_ids),
                    len(representatives),
                )

        if len(processed_indices) != limit:
            raise ValueError(f'processed {len(processed_indices)} scenes, expected {limit}')
        results = {}
        for name in VARIANT_ORDER:
            result_string, result_dict = evaluate_annotations(
                dataset, annotations[name], processed_indices
            )
            results[name] = result_dict
            save_variant_results(
                output_dir, name, annotations[name], result_string, result_dict
            )
            logger.info('%s\n%s', name, result_string)

        equivalence_differences = validate_equivalence(
            results['original'], results['f_f']
        )
        result_rows = detection_rows(results)
        proposal_rows = finalized_diagnostic_rows(proposal_store)
        gt_rows = finalized_diagnostic_rows(gt_store)
        alpha_rows = finalized_alpha_rows(alpha_store)
        if any(row['n_down_0_7'] for row in proposal_rows):
            raise ValueError('proposal-level N_down_0.7 invariant failed')
        if any(row['n_down_0_7'] for row in gt_rows):
            raise ValueError('GT-level N_down_0.7 sanity invariant failed')

        matching = {
            **match_totals,
            'matched_proposal_ratio': (
                0.0
                if match_totals['all_proposal_count'] == 0
                else match_totals['matched_positive_proposal_count']
                / match_totals['all_proposal_count']
            ),
            'matched_gt_ratio': (
                0.0
                if match_totals['all_gt_count'] == 0
                else match_totals['matched_unique_gt_count']
                / match_totals['all_gt_count']
            ),
        }
        deltas = {
            row['variant']: row['delta_3d_moderate']
            for row in result_rows
            if row['variant'] in ORACLE_NAMES
        }
        proposal_all = {
            row['oracle']: {
                key: value
                for key, value in row.items()
                if key not in ('oracle', 'slice')
            }
            for row in proposal_rows
            if row['slice'] == 'All'
        }
        soft_alpha_all = finalize_alpha_sufficient(alpha_store['All'])
        final_hashes = source_hashes(args)
        if final_hashes != initial_hashes:
            raise ValueError('frozen input/source hash changed during the run')
        write_json(
            output_dir / 'source_hashes.json',
            {'before': initial_hashes, 'after': final_hashes},
        )
        summary = {
            'status': 'complete',
            'candidate_only': True,
            'scene_count': len(processed_indices),
            'seed': args.seed,
            'runtime_seconds': time.time() - start_time,
            'equivalence': {
                'status': 'passed',
                'ap_absolute_differences': equivalence_differences,
            },
            'matching': matching,
            'detection_rows': result_rows,
            'deltas_3d_moderate': deltas,
            'proposal_rows': proposal_rows,
            'gt_sanity_rows': gt_rows,
            'soft_alpha_rows': alpha_rows,
            'proposal_all': proposal_all,
            'soft_alpha_all': soft_alpha_all,
            'decision': {
                'outcome': (
                    'single_seed_candidate_only'
                    if args.max_samples == 0
                    else 'smoke_only_no_scientific_decision'
                )
            },
        }
        write_json(output_dir / 'matching_summary.json', matching)
        write_json(output_dir / 'summary.json', summary)
        write_csv(
            output_dir / 'detection_results.csv',
            ('variant', 'method', *DETECTION_COLUMNS, 'delta_3d_moderate'),
            result_rows,
        )
        diagnostic_fields = (
            'oracle', 'slice', 'count', 'selection_rate', 'mean_selected_gain',
            'delta_iou_oracle', 'n_up_0_7', 'n_down_0_7',
        )
        write_csv(
            output_dir / 'proposal_diagnostics.csv',
            diagnostic_fields,
            proposal_rows,
        )
        write_csv(output_dir / 'gt_sanity.csv', diagnostic_fields, gt_rows)
        write_csv(
            output_dir / 'soft_alpha.csv',
            tuple(alpha_rows[0].keys()),
            alpha_rows,
        )
        (output_dir / 'report.md').write_text(
            render_seed_report(summary), encoding='utf-8'
        )
        logger.info('V6-CS seed %d completed', args.seed)
    except Exception as error:
        summary = {
            'status': 'invalid',
            'failure_reason': f'{type(error).__name__}: {error}',
            'runtime_seconds': time.time() - start_time,
            'seed': args.seed,
        }
        write_json(output_dir / 'summary.json', summary)
        (output_dir / 'report.md').write_text(
            render_seed_report(summary), encoding='utf-8'
        )
        logger.exception('V6-CS invalid')
        raise


if __name__ == '__main__':
    main()
