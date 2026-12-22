"""Pure scientific core for the V6-Quick P/F localization Oracle.

This module intentionally depends only on NumPy and the Python standard
library. CUDA inference, KITTI conversion, and evaluation live in
``run_v6_quick_oracle.py``.
"""

from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np


DETECTION_METRIC_KEYS = (
    'Car_3d/easy_R40',
    'Car_3d/moderate_R40',
    'Car_3d/hard_R40',
    'Car_bev/moderate_R40',
)

DETECTION_COLUMNS = ('3d_easy', '3d_moderate', '3d_hard', 'bev_moderate')
DETECTION_ROW_ORDER = (
    'Original VirConv-T',
    'V6 F/F',
    'F/P',
    'Whole-box Oracle',
    'Oracle - F/F',
)
SLICE_ORDER = ('All', 'Easy', 'Moderate', 'Hard', '0-15m', '15-30m', '30-45m', '45m+')


@dataclass(frozen=True)
class FixedMatch:
    gt_index: np.ndarray
    proposal_iou: np.ndarray
    matched_mask: np.ndarray


def _finite_array(values, name):
    array = np.asarray(values, dtype=np.float64)
    if not np.isfinite(array).all():
        raise ValueError(f'{name} contains non-finite values')
    return array


def fixed_match(iou_matrix, threshold=0.6):
    """Match every proposal to its maximum-IoU GT once."""
    matrix = _finite_array(iou_matrix, 'proposal-to-GT IoU matrix')
    if matrix.ndim != 2:
        raise ValueError('proposal-to-GT IoU matrix must be 2D')
    if threshold != 0.6:
        raise ValueError('V6-Q freezes the proposal matching threshold at 0.6')
    if matrix.shape[1] == 0:
        count = matrix.shape[0]
        return FixedMatch(
            gt_index=np.full(count, -1, dtype=np.int64),
            proposal_iou=np.zeros(count, dtype=np.float64),
            matched_mask=np.zeros(count, dtype=bool),
        )
    best_gt = matrix.argmax(axis=1).astype(np.int64)
    best_iou = matrix[np.arange(len(best_gt)), best_gt]
    matched = best_iou >= threshold
    return FixedMatch(
        gt_index=np.where(matched, best_gt, -1),
        proposal_iou=best_iou,
        matched_mask=matched,
    )


def validate_alignment(proposal_ids_f, proposal_ids_p, boxes_f, boxes_p):
    ids_f = np.asarray(proposal_ids_f)
    ids_p = np.asarray(proposal_ids_p)
    boxes_f = np.asarray(boxes_f)
    boxes_p = np.asarray(boxes_p)
    if ids_f.ndim != 1 or ids_p.ndim != 1 or not np.array_equal(ids_f, ids_p):
        raise ValueError('F/P proposal_id alignment failed')
    if boxes_f.shape != boxes_p.shape or boxes_f.ndim != 2 or boxes_f.shape[1] < 7:
        raise ValueError('paired F/P boxes must have identical Nx7+ shapes')
    if len(ids_f) != len(boxes_f):
        raise ValueError('proposal_id count does not match paired box count')
    _finite_array(boxes_f, 'F boxes')
    _finite_array(boxes_p, 'P boxes')
    return True


def select_oracle_boxes(boxes_f, boxes_p, matched_gt_index, iou_f, iou_p):
    boxes_f = np.asarray(boxes_f)
    boxes_p = np.asarray(boxes_p)
    matched_gt_index = np.asarray(matched_gt_index, dtype=np.int64)
    iou_f = _finite_array(iou_f, 'F paired IoU')
    iou_p = _finite_array(iou_p, 'P paired IoU')
    if boxes_f.shape != boxes_p.shape or boxes_f.ndim != 2 or boxes_f.shape[1] < 7:
        raise ValueError('paired F/P boxes must have identical Nx7+ shapes')
    count = len(boxes_f)
    if matched_gt_index.shape != (count,) or iou_f.shape != (count,) or iou_p.shape != (count,):
        raise ValueError('Oracle vectors must align one-to-one with proposals')
    use_p = (matched_gt_index >= 0) & (iou_p > iou_f)
    selected = boxes_f.copy()
    selected[use_p] = boxes_p[use_p]
    return selected, use_p


def empty_sufficient():
    return {
        'count': 0,
        'p_win_count': 0,
        'p_gain_sum': 0.0,
        'f_win_count': 0,
        'f_gain_sum': 0.0,
        'delta_iou_sum': 0.0,
        'n_up_0_7': 0,
        'n_down_0_7': 0,
    }


def mechanism_sufficient(iou_f, iou_p):
    iou_f = _finite_array(iou_f, 'F IoU')
    iou_p = _finite_array(iou_p, 'P IoU')
    if iou_f.ndim != 1 or iou_p.shape != iou_f.shape:
        raise ValueError('F/P IoUs must be aligned one-dimensional vectors')
    p_win = iou_p > iou_f
    f_win = iou_f > iou_p
    iou_oracle = np.maximum(iou_f, iou_p)
    stats = {
        'count': int(len(iou_f)),
        'p_win_count': int(p_win.sum()),
        'p_gain_sum': float((iou_p[p_win] - iou_f[p_win]).sum()),
        'f_win_count': int(f_win.sum()),
        'f_gain_sum': float((iou_f[f_win] - iou_p[f_win]).sum()),
        'delta_iou_sum': float((iou_oracle - iou_f).sum()),
        'n_up_0_7': int(((iou_f < 0.7) & (iou_oracle >= 0.7)).sum()),
        'n_down_0_7': int(((iou_f >= 0.7) & (iou_oracle < 0.7)).sum()),
    }
    if stats['n_down_0_7'] != 0:
        raise ValueError('Oracle invariant failed: N_down_0.7 must be zero')
    return stats


def merge_sufficient(left, right):
    merged = empty_sufficient()
    for key in merged:
        merged[key] = left.get(key, 0) + right.get(key, 0)
    merged['count'] = int(merged['count'])
    merged['p_win_count'] = int(merged['p_win_count'])
    merged['f_win_count'] = int(merged['f_win_count'])
    merged['n_up_0_7'] = int(merged['n_up_0_7'])
    merged['n_down_0_7'] = int(merged['n_down_0_7'])
    return merged


def finalize_sufficient(stats):
    count = int(stats['count'])
    p_wins = int(stats['p_win_count'])
    f_wins = int(stats['f_win_count'])
    return {
        'count': count,
        'r_p': None if count == 0 else p_wins / count,
        'g_p': None if p_wins == 0 else stats['p_gain_sum'] / p_wins,
        'g_f': None if f_wins == 0 else stats['f_gain_sum'] / f_wins,
        'delta_iou_oracle': None if count == 0 else stats['delta_iou_sum'] / count,
        'n_up_0_7': int(stats['n_up_0_7']),
        'n_down_0_7': int(stats['n_down_0_7']),
    }


def mechanism_row(iou_f, iou_p):
    return finalize_sufficient(mechanism_sufficient(iou_f, iou_p))


def slice_sufficient(iou_f, iou_p, difficulty, distance):
    iou_f = _finite_array(iou_f, 'F IoU')
    iou_p = _finite_array(iou_p, 'P IoU')
    difficulty = np.asarray(difficulty, dtype=np.int64)
    distance = _finite_array(distance, 'GT distance')
    if not (iou_f.shape == iou_p.shape == difficulty.shape == distance.shape):
        raise ValueError('slice metadata must align with paired matched IoUs')
    masks = {
        'All': np.ones(len(iou_f), dtype=bool),
        'Easy': difficulty == 0,
        'Moderate': difficulty == 1,
        'Hard': difficulty == 2,
        '0-15m': (distance >= 0) & (distance < 15),
        '15-30m': (distance >= 15) & (distance < 30),
        '30-45m': (distance >= 30) & (distance < 45),
        '45m+': distance >= 45,
    }
    return {name: mechanism_sufficient(iou_f[mask], iou_p[mask]) for name, mask in masks.items()}


def matching_summary(all_proposals, matched_proposals, all_gt, matched_gt_indices):
    all_proposals = int(all_proposals)
    matched_proposals = int(matched_proposals)
    all_gt = int(all_gt)
    matched_gt_indices = np.asarray(matched_gt_indices, dtype=np.int64)
    unique_gt = int(len(np.unique(matched_gt_indices[matched_gt_indices >= 0])))
    if matched_proposals > all_proposals or unique_gt > all_gt:
        raise ValueError('matching counts are internally inconsistent')
    return {
        'all_proposal_count': all_proposals,
        'matched_positive_proposal_count': matched_proposals,
        'matched_proposal_ratio': 0.0 if all_proposals == 0 else matched_proposals / all_proposals,
        'all_gt_count': all_gt,
        'matched_unique_gt_count': unique_gt,
        'matched_gt_ratio': 0.0 if all_gt == 0 else unique_gt / all_gt,
    }


def extract_detection_row(result_dict):
    missing = [key for key in DETECTION_METRIC_KEYS if key not in result_dict]
    if missing:
        raise KeyError(f'missing KITTI R40 metrics: {missing}')
    values = [float(result_dict[key]) for key in DETECTION_METRIC_KEYS]
    if not all(math.isfinite(value) for value in values):
        raise ValueError('KITTI metrics contain non-finite values')
    return dict(zip(DETECTION_COLUMNS, values))


def validate_equivalence(original, ff, tolerance=0.001):
    original_row = extract_detection_row(original)
    ff_row = extract_detection_row(ff)
    differences = {key: abs(ff_row[key] - original_row[key]) for key in DETECTION_COLUMNS}
    invalid = {key: value for key, value in differences.items() if value >= tolerance}
    if invalid:
        raise ValueError(f'F/F equivalence failed: {invalid}')
    return differences


def detection_rows(original, ff, fp, oracle):
    rows = {
        'Original VirConv-T': extract_detection_row(original),
        'V6 F/F': extract_detection_row(ff),
        'F/P': extract_detection_row(fp),
        'Whole-box Oracle': extract_detection_row(oracle),
    }
    rows['Oracle - F/F'] = {
        key: rows['Whole-box Oracle'][key] - rows['V6 F/F'][key] for key in DETECTION_COLUMNS
    }
    return [{'method': name, **rows[name]} for name in DETECTION_ROW_ORDER]


def decide_v6q(delta_ap, delta_iou):
    delta_ap = float(delta_ap)
    delta_iou = float(delta_iou)
    if not math.isfinite(delta_ap) or not math.isfinite(delta_iou):
        raise ValueError('decision metrics must be finite')
    if delta_ap >= 0.50:
        outcome = 'strong_go_full_v6_candidate'
    elif delta_ap >= 0.20:
        outcome = 'weak_go_component_oracle'
    elif delta_iou >= 0.01:
        outcome = 'discordant_repeat_second_seed'
    else:
        outcome = 'no_go'
    return {'outcome': outcome, 'delta_ap': delta_ap, 'delta_iou': delta_iou}


def render_report(summary):
    if summary.get('status') != 'complete':
        return '# V6-Quick Oracle\n\n**INVALID RUN**\n\n' + summary.get('failure_reason', 'unknown failure') + '\n'
    lines = [
        '# V6-Quick Oracle', '',
        '> Candidate-only inference screen. This is not a trained-model improvement claim.', '',
        '## Validity', '',
        f"- F/F equivalence: {summary['equivalence']['status']}",
        f"- N_down_0.7: {summary['mechanism_rows'][0]['n_down_0_7']}", '',
        '## Matching sanity', '',
        f"- Matched proposal ratio: {summary['matching']['matched_proposal_ratio']:.6f}",
        f"- Matched unique GT: {summary['matching']['matched_unique_gt_count']} / {summary['matching']['all_gt_count']}", '',
        '## Detection results', '',
        '| Method | 3D Easy | 3D Mod. | 3D Hard | BEV Mod. |',
        '|---|---:|---:|---:|---:|',
    ]
    for row in summary['detection_rows']:
        lines.append('| {method} | {3d_easy:.4f} | {3d_moderate:.4f} | {3d_hard:.4f} | {bev_moderate:.4f} |'.format(**row))
    lines += ['', '## Mechanism diagnostics', '',
              '| Slice | R_P | G_P | G_F | Delta IoU Oracle | N up 0.7 | N down 0.7 |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for row in summary['mechanism_rows']:
        values = dict(row)
        for key in ('r_p', 'g_p', 'g_f', 'delta_iou_oracle'):
            values[key] = 'NA' if values[key] is None else f"{values[key]:.6f}"
        lines.append('| {slice} | {r_p} | {g_p} | {g_f} | {delta_iou_oracle} | {n_up_0_7} | {n_down_0_7} |'.format(**values))
    lines += ['', '## Decision', '', f"`{summary['decision']['outcome']}`", '']
    return '\n'.join(lines)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
