"""Deterministic diagnostic case selection, without replacement by frame."""

import json

import numpy as np

from .summarize_visualization import number, truth


def patch_key(row):
    return (row['experiment'], row['frame_id'], int(row['patch_x']), int(row['patch_y']))


def select_cases(patches, folds, summaries):
    lookup = {}
    for row in patches:
        lookup.setdefault(patch_key(row), {})[row['method']] = row
    candidates = []
    for key, methods in sorted(lookup.items()):
        guided = methods.get('similarity_guided', methods.get('recursive_r05'))
        if guided is None:
            continue
        sparse = methods.get('sparse_fit')
        good = truth(guided['valid'])
        mae = number(guided['height_mae_m'])
        sparse_mae = number(sparse['height_mae_m']) if sparse and truth(sparse['valid']) else float('nan')
        weight = number(guided['source_continuity_weight'])
        categories = []
        if (guided['density_band'] == '40-50m' and good and np.isfinite(sparse_mae)
                and sparse_mae <= .05):
            categories.append('A_flat')
        if good and np.isfinite(sparse_mae) and sparse_mae - mae >= .02:
            categories.append('B_guided_success')
        if good and np.isfinite(sparse_mae) and mae - sparse_mae >= .02:
            categories.append('C_guided_failure')
        if key[0] == 'R1-E':
            categories.append('D_N%d' % int(guided['point_count']))
        if good and weight >= .75 and mae > .2:
            categories.append('E_high_similarity_high_error')
        if not good:
            categories.append('F_unavailable')
        for category in categories:
            candidates.append((category, key, guided, mae))
    quotas = [('A_flat', 2), ('B_guided_success', 2), ('C_guided_failure', 2),
              ('D_N1', 1), ('D_N2', 1), ('D_N3', 1),
              ('E_high_similarity_high_error', 2), ('F_unavailable', 1)]
    selected, used, missing = [], set(), {}
    for category, quota in quotas:
        pool = [c for c in candidates if c[0] == category]
        finite = [c[3] for c in pool if np.isfinite(c[3])]
        median = float(np.median(finite)) if finite else 0.
        # One median representative plus one extreme for failure categories.
        for slot in range(quota):
            available = [c for c in pool if c[1][1] not in used]
            if not available:
                missing[category] = missing.get(category, 0) + 1
                continue
            extreme = slot == 1 and category in ('C_guided_failure', 'E_high_similarity_high_error')
            def rank(c):
                error = c[3] if np.isfinite(c[3]) else median
                return (not np.isfinite(c[3]), (-error if extreme else abs(error - median)), c[1])
            _, key, guided, _ = min(available, key=rank)
            method = guided['method']
            target_folds = folds[key + (method,)]
            valid_folds = [r for r in target_folds if truth(r['valid'])]
            compatible = []
            for row in valid_folds:
                index = int(row['holdout_index'])
                sparse_fold = next((r for r in folds.get(key + ('sparse_fit',), [])
                                    if int(r['holdout_index']) == index and truth(r['valid'])), None)
                difference = (number(sparse_fold['absolute_error_m']) - number(row['absolute_error_m'])
                              if sparse_fold else float('nan'))
                if ((category == 'B_guided_success' and difference >= .02)
                        or (category == 'C_guided_failure' and difference <= -.02)
                        or (category == 'E_high_similarity_high_error' and number(row['absolute_error_m']) > .2)
                        or category not in ('B_guided_success', 'C_guided_failure', 'E_high_similarity_high_error')):
                    compatible.append(row)
            valid_folds = compatible or valid_folds
            fold_median = np.median([number(r['absolute_error_m']) for r in valid_folds]) if valid_folds else 0.
            reference = min(valid_folds or target_folds, key=lambda r: (
                abs(number(r['absolute_error_m']) - fold_median) if truth(r['valid']) else 0.,
                int(r['holdout_index'])))
            hi = int(reference['holdout_index'])
            expectations = {}
            for name in lookup[key]:
                ref = next(r for r in folds[key + (name,)] if int(r['holdout_index']) == hi)
                expectations[name] = {'valid': truth(ref['valid']),
                                      'predicted_z_m': number(ref['predicted_z_m']) if truth(ref['valid']) else None,
                                      'absolute_error_m': number(ref['absolute_error_m']) if truth(ref['valid']) else None}
            ground_sources = summaries[key[0]].get('ground_sources', {})
            selected.append({
                'category': category, 'selection_role': 'extreme' if extreme else 'median_representative',
                'experiment': key[0], 'frame_id': key[1], 'patch_x': key[2], 'patch_y': key[3],
                'density_band': guided['density_band'], 'point_count': guided['point_count'],
                'height_mae_m': guided['height_mae_m'], 'holdout_index': hi,
                'holdout_x_m': reference['holdout_x_m'], 'holdout_y_m': reference['holdout_y_m'],
                'holdout_z_m': reference['holdout_z_m'],
                'expected_ground_source': next(iter(ground_sources)) if len(ground_sources) == 1 else 'unknown',
                'expected_predictions_json': json.dumps(expectations, allow_nan=False),
            })
            used.add(key[1])
    return selected, {'requested_count': 12, 'selected_count': len(selected),
                      'missing_by_category': missing,
                      'rules': {'flat_sparse_mae_max_m': .05, 'minimum_method_difference_m': .02,
                                'high_source_weight_min': .75, 'high_error_min_m': .2,
                                'unique_frames': True,
                                'order': [q[0] for q in quotas]}}
