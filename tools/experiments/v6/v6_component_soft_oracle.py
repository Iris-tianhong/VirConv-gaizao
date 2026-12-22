"""NumPy-only scientific core for the frozen V6-CS experiment."""

import math

import numpy as np


ALPHAS = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float64)
COMPONENT_INDICES = {
    'xy': (0, 1),
    'vertical': (2, 5),
    'lw': (3, 4),
    'yaw': (6,),
}
COMPONENT_NAMES = tuple(COMPONENT_INDICES)
ORACLE_NAMES = (*COMPONENT_NAMES, 'whole_hard', 'whole_soft')


def _boxes(values, name):
    array = np.asarray(values)
    if array.ndim != 2 or array.shape[1] != 7:
        raise ValueError(f'{name} must have decoded physical shape Nx7')
    if not np.isfinite(array).all():
        raise ValueError(f'{name} contains non-finite values')
    return array


def _paired_boxes(boxes_f, boxes_p):
    boxes_f = _boxes(boxes_f, 'F boxes')
    boxes_p = _boxes(boxes_p, 'P boxes')
    if boxes_f.shape != boxes_p.shape:
        raise ValueError('F/P boxes must have identical shapes')
    return boxes_f, boxes_p


def wrap_angle(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def replace_component(boxes_f, boxes_p, component):
    boxes_f, boxes_p = _paired_boxes(boxes_f, boxes_p)
    if component not in COMPONENT_INDICES:
        raise ValueError(f'unknown component: {component}')
    mixed = boxes_f.copy()
    indices = COMPONENT_INDICES[component]
    mixed[:, indices] = boxes_p[:, indices]
    return mixed


def interpolate_physical_boxes(boxes_p, boxes_f, alpha):
    boxes_f, boxes_p = _paired_boxes(boxes_f, boxes_p)
    alpha = float(alpha)
    if not math.isfinite(alpha) or alpha < 0 or alpha > 1:
        raise ValueError('alpha must be finite and within [0, 1]')
    if alpha == 0:
        return boxes_p.copy()
    if alpha == 1:
        return boxes_f.copy()
    interpolated = boxes_p.copy()
    interpolated[:, :6] = boxes_p[:, :6] + alpha * (boxes_f[:, :6] - boxes_p[:, :6])
    yaw_delta = wrap_angle(boxes_f[:, 6] - boxes_p[:, 6])
    interpolated[:, 6] = wrap_angle(boxes_p[:, 6] + alpha * yaw_delta)
    if np.any(interpolated[:, 3:6] <= 0):
        raise ValueError('interpolated physical box has non-positive dimensions')
    return interpolated


def select_soft_boxes(boxes_f, candidate_boxes, candidate_ious, matched_gt_index,
                      alphas=ALPHAS, tie_tolerance=1e-12):
    boxes_f = _boxes(boxes_f, 'F boxes')
    candidates = np.asarray(candidate_boxes)
    ious = np.asarray(candidate_ious, dtype=np.float64)
    gt_index = np.asarray(matched_gt_index, dtype=np.int64)
    alphas = np.asarray(alphas, dtype=np.float64)
    count = len(boxes_f)
    if candidates.shape != (count, len(alphas), boxes_f.shape[1]):
        raise ValueError('Soft candidates must have shape NxAxD')
    if ious.shape != (count, len(alphas)):
        raise ValueError('Soft candidate IoUs must have shape NxA')
    if gt_index.shape != (count,):
        raise ValueError('matched GT indices must align with Soft candidates')
    if not np.isfinite(candidates).all() or not np.isfinite(ious).all():
        raise ValueError('Soft candidates and IoUs must be finite')
    if not np.all(np.diff(alphas) > 0) or alphas[0] != 0 or alphas[-1] != 1:
        raise ValueError('Soft alphas must be increasing from P=0 to F=1')

    max_iou = ious.max(axis=1)
    tied = ious >= (max_iou[:, None] - tie_tolerance)
    best_index = len(alphas) - 1 - np.argmax(tied[:, ::-1], axis=1)
    unmatched = gt_index < 0
    best_index[unmatched] = len(alphas) - 1
    rows = np.arange(count)
    selected = candidates[rows, best_index].copy()
    selected[unmatched] = boxes_f[unmatched]
    selected_iou = ious[rows, best_index]
    endpoint_best = np.maximum(ious[:, 0], ious[:, -1])
    if np.any(selected_iou[~unmatched] < endpoint_best[~unmatched] - 1e-6):
        raise ValueError('Soft selected IoU violates endpoint dominance')
    return selected, best_index, selected_iou


def representative_proposal_indices(gt_index, initial_iou, proposal_ids):
    gt_index = np.asarray(gt_index, dtype=np.int64)
    initial_iou = np.asarray(initial_iou, dtype=np.float64)
    proposal_ids = np.asarray(proposal_ids, dtype=np.int64)
    if gt_index.ndim != 1 or initial_iou.shape != gt_index.shape or proposal_ids.shape != gt_index.shape:
        raise ValueError('representative proposal vectors must align')
    representatives = []
    for gt_id in np.unique(gt_index[gt_index >= 0]):
        candidates = np.flatnonzero(gt_index == gt_id)
        order = np.lexsort((proposal_ids[candidates], -initial_iou[candidates]))
        representatives.append(int(candidates[order[0]]))
    return np.asarray(representatives, dtype=np.int64)


def empty_oracle_sufficient():
    return {
        'count': 0,
        'selection_count': 0,
        'selected_gain_sum': 0.0,
        'delta_iou_sum': 0.0,
        'n_up_0_7': 0,
        'n_down_0_7': 0,
    }


def oracle_sufficient(iou_f, iou_oracle):
    iou_f = np.asarray(iou_f, dtype=np.float64)
    iou_oracle = np.asarray(iou_oracle, dtype=np.float64)
    if iou_f.ndim != 1 or iou_oracle.shape != iou_f.shape:
        raise ValueError('F and Oracle IoUs must be aligned vectors')
    if not np.isfinite(iou_f).all() or not np.isfinite(iou_oracle).all():
        raise ValueError('F and Oracle IoUs must be finite')
    gain = iou_oracle - iou_f
    if np.any(gain < -1e-6):
        raise ValueError('Oracle selected a lower-IoU proposal')
    selected = gain > 1e-12
    sufficient = {
        'count': int(len(gain)),
        'selection_count': int(selected.sum()),
        'selected_gain_sum': float(gain[selected].sum()),
        'delta_iou_sum': float(gain.sum()),
        'n_up_0_7': int(((iou_f < .7) & (iou_oracle >= .7)).sum()),
        'n_down_0_7': int(((iou_f >= .7) & (iou_oracle < .7)).sum()),
    }
    if sufficient['n_down_0_7']:
        raise ValueError('proposal-level N_down_0.7 must be zero')
    return sufficient


def merge_oracle_sufficient(left, right):
    merged = empty_oracle_sufficient()
    for key in merged:
        merged[key] = left.get(key, 0) + right.get(key, 0)
    for key in ('count', 'selection_count', 'n_up_0_7', 'n_down_0_7'):
        merged[key] = int(merged[key])
    return merged


def finalize_oracle_sufficient(sufficient):
    count = int(sufficient['count'])
    selected = int(sufficient['selection_count'])
    return {
        'count': count,
        'selection_rate': None if count == 0 else selected / count,
        'mean_selected_gain': None if selected == 0 else sufficient['selected_gain_sum'] / selected,
        'delta_iou_oracle': None if count == 0 else sufficient['delta_iou_sum'] / count,
        'n_up_0_7': int(sufficient['n_up_0_7']),
        'n_down_0_7': int(sufficient['n_down_0_7']),
    }


def empty_alpha_sufficient():
    return {'count': 0, 'counts': [0] * len(ALPHAS)}


def alpha_sufficient(alpha_indices):
    indices = np.asarray(alpha_indices, dtype=np.int64)
    if indices.ndim != 1 or np.any(indices < 0) or np.any(indices >= len(ALPHAS)):
        raise ValueError('alpha indices must be a one-dimensional vector in [0, 4]')
    counts = np.bincount(indices, minlength=len(ALPHAS))
    return {'count': int(len(indices)), 'counts': [int(value) for value in counts]}


def merge_alpha_sufficient(left, right):
    return {
        'count': int(left.get('count', 0) + right.get('count', 0)),
        'counts': [int(a + b) for a, b in zip(left.get('counts', [0] * len(ALPHAS)),
                                               right.get('counts', [0] * len(ALPHAS)))],
    }


def finalize_alpha_sufficient(sufficient):
    count = int(sufficient['count'])
    counts = [int(value) for value in sufficient['counts']]
    if len(counts) != len(ALPHAS) or sum(counts) != count:
        raise ValueError('alpha sufficient statistics are inconsistent')
    ratios = [None if count == 0 else value / count for value in counts]
    interior = sum(counts[1:4])
    return {
        'count': count,
        'counts': counts,
        'ratios': ratios,
        'r_interior': None if count == 0 else interior / count,
    }


def slice_masks(difficulty, distance):
    difficulty = np.asarray(difficulty, dtype=np.int64)
    distance = np.asarray(distance, dtype=np.float64)
    if difficulty.ndim != 1 or distance.shape != difficulty.shape:
        raise ValueError('difficulty and distance must be aligned vectors')
    return {
        'All': np.ones(len(difficulty), dtype=bool),
        'Easy': difficulty == 0,
        'Moderate': difficulty == 1,
        'Hard': difficulty == 2,
        '0-15m': (distance >= 0) & (distance < 15),
        '15-30m': (distance >= 15) & (distance < 30),
        '30-45m': (distance >= 30) & (distance < 45),
        '45m+': distance >= 45,
    }


def _validate_seed_summaries(seed_summaries):
    if len(seed_summaries) != 2:
        raise ValueError('cross-seed decision requires exactly two full seed summaries')
    by_seed = {int(summary.get('seed', -1)): summary for summary in seed_summaries}
    if set(by_seed) != {1024, 2048}:
        raise ValueError('cross-seed decision requires full seed 1024 and 2048 summaries')
    for summary in by_seed.values():
        if summary.get('status') != 'complete' or summary.get('scene_count') != 3769:
            raise ValueError('cross-seed decision requires complete full seed runs')
    return [by_seed[1024], by_seed[2048]]


def decide_cross_seed(seed_summaries):
    summaries = _validate_seed_summaries(seed_summaries)
    hard = [summary['deltas_3d_moderate']['whole_hard'] for summary in summaries]
    if all(value >= .5 for value in hard):
        headroom = 'strong_go_confirmed'
    elif all(value >= .2 for value in hard):
        headroom = 'weak_go_confirmed'
    elif sum(value >= .2 for value in hard) == 1:
        headroom = 'third_seed_required'
    else:
        headroom = 'stop_and_audit'

    if headroom not in ('strong_go_confirmed', 'weak_go_confirmed'):
        return {'headroom': headroom, 'component_scope': 'deferred', 'routing_form': 'deferred'}

    component_names = COMPONENT_NAMES
    vertical_ok = True
    for summary in summaries:
        deltas = summary['deltas_3d_moderate']
        component_deltas = [deltas[name] for name in component_names]
        stats = summary['proposal_all']
        best_iou = max(stats[name]['delta_iou_oracle'] for name in component_names)
        best_up = max(stats[name]['n_up_0_7'] for name in component_names)
        vertical_ok &= (
            deltas['vertical'] == max(component_deltas)
            and deltas['vertical'] >= .5
            and deltas['vertical'] >= .5 * deltas['whole_hard']
            and stats['vertical']['delta_iou_oracle'] >= .9 * best_iou
            and stats['vertical']['n_up_0_7'] >= .9 * best_up
        )
    component_scope = ('vertical_routing_candidate' if vertical_ok
                       else 'four_task_routing_candidate')

    soft_hard = [summary['deltas_3d_moderate']['whole_soft']
                 - summary['deltas_3d_moderate']['whole_hard'] for summary in summaries]
    soft_iou_better = all(
        summary['proposal_all']['whole_soft']['delta_iou_oracle']
        > summary['proposal_all']['whole_hard']['delta_iou_oracle']
        for summary in summaries
    )
    interior = [summary['soft_alpha_all']['r_interior'] for summary in summaries]
    if all(value >= .2 for value in soft_hard) and soft_iou_better and all(value >= .1 for value in interior):
        routing_form = 'continuous_routing_candidate'
    elif all(-.2 <= value <= .2 for value in soft_hard):
        routing_form = 'hard_routing_candidate'
    elif all(value < 0 for value in soft_hard) and soft_iou_better:
        routing_form = 'hard_routing_candidate'
    else:
        routing_form = 'third_seed_required'
    return {
        'headroom': headroom,
        'component_scope': component_scope,
        'routing_form': routing_form,
        'whole_hard_deltas': hard,
        'soft_minus_hard_deltas': soft_hard,
        'interior_alpha_ratios': interior,
    }
