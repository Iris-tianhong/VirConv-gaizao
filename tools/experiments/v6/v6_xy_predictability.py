"""Pure scientific core for the frozen V6-P1 predictability probe."""

import hashlib
import json

import numpy as np


FEATURE_NAMES = (
    'dx', 'dy', 'dxy', 'delta_radial', 'delta_tangential',
    'distance', 'fusion_score', 'proposal_score',
)
SPLIT_SEED = 20260829
SPLIT_COUNTS = (2261, 754, 754)


def _finite_vector(values, name):
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or not np.isfinite(array).all():
        raise ValueError(f'{name} must be a finite vector')
    return array


def make_frame_split(frame_ids):
    ordered = sorted(str(value) for value in frame_ids)
    if len(ordered) != 3769 or len(set(ordered)) != 3769:
        raise ValueError('V6-P1 split requires 3769 unique frame IDs')
    permutation = np.random.RandomState(SPLIT_SEED).permutation(len(ordered))
    shuffled = [ordered[index] for index in permutation]
    n_train, n_calibration, n_held = SPLIT_COUNTS
    split = {
        'split_seed': SPLIT_SEED,
        'explore_train': shuffled[:n_train],
        'calibration': shuffled[n_train:n_train + n_calibration],
        'held_out': shuffled[n_train + n_calibration:n_train + n_calibration + n_held],
    }
    canonical = json.dumps(split, ensure_ascii=False, sort_keys=True, separators=(',', ':'))
    split['sha256'] = hashlib.sha256(canonical.encode('utf-8')).hexdigest()
    return split


def verify_frame_split(split):
    required = ('explore_train', 'calibration', 'held_out')
    if split.get('split_seed') != SPLIT_SEED:
        raise ValueError('V6-P1 split seed mismatch')
    if tuple(len(split.get(name, [])) for name in required) != SPLIT_COUNTS:
        raise ValueError('V6-P1 split counts mismatch')
    all_ids = sum((list(split[name]) for name in required), [])
    if len(set(all_ids)) != 3769:
        raise ValueError('V6-P1 split frame IDs overlap or are missing')
    without_hash = {key: value for key, value in split.items() if key != 'sha256'}
    canonical = json.dumps(
        without_hash, ensure_ascii=False, sort_keys=True, separators=(',', ':'))
    expected = hashlib.sha256(canonical.encode('utf-8')).hexdigest()
    if split.get('sha256') != expected:
        raise ValueError('V6-P1 split SHA-256 mismatch')
    return True


def inference_scores(raw_scores, already_normalized):
    raw = _finite_vector(raw_scores, 'scores')
    if bool(already_normalized):
        return raw.copy()
    positive = raw >= 0
    result = np.empty_like(raw)
    result[positive] = 1.0 / (1.0 + np.exp(-raw[positive]))
    exp_value = np.exp(raw[~positive])
    result[~positive] = exp_value / (1.0 + exp_value)
    return result


def build_features(boxes_f, boxes_p, fusion_score, proposal_score, epsilon=1e-6):
    boxes_f = np.asarray(boxes_f, dtype=np.float64)
    boxes_p = np.asarray(boxes_p, dtype=np.float64)
    if boxes_f.ndim != 2 or boxes_f.shape[1] != 7 or boxes_p.shape != boxes_f.shape:
        raise ValueError('F/P boxes must be aligned decoded Nx7 boxes')
    fusion_score = _finite_vector(fusion_score, 'Fusion score')
    proposal_score = _finite_vector(proposal_score, 'proposal score')
    if len(fusion_score) != len(boxes_f) or len(proposal_score) != len(boxes_f):
        raise ValueError('score count does not align with F/P boxes')
    delta = boxes_f[:, :2] - boxes_p[:, :2]
    dxy = np.linalg.norm(delta, axis=1)
    distance = np.linalg.norm(boxes_f[:, :2], axis=1)
    radial = boxes_f[:, :2] / (distance[:, None] + epsilon)
    tangential = np.stack([-radial[:, 1], radial[:, 0]], axis=1)
    delta_radial = np.sum(delta * radial, axis=1)
    delta_tangential = np.sum(delta * tangential, axis=1)
    return np.column_stack([
        delta[:, 0], delta[:, 1], dxy, delta_radial, delta_tangential,
        distance, fusion_score, proposal_score,
    ])


def build_policy_targets(valid, matched_positive, continuous_gain):
    valid = np.asarray(valid, dtype=bool)
    matched = np.asarray(matched_positive, dtype=bool)
    gain = np.asarray(continuous_gain, dtype=np.float64)
    if valid.ndim != 1 or matched.shape != valid.shape or gain.shape != valid.shape:
        raise ValueError('policy target vectors must align')
    if np.any(matched & ~valid):
        raise ValueError('matched positive proposal cannot be invalid')
    if not np.isfinite(gain[matched]).all():
        raise ValueError('matched positive gains must be finite')
    stored_gain = gain.copy()
    stored_gain[~matched] = np.nan
    label = np.zeros(len(valid), dtype=np.uint8)
    label[valid & matched & (stored_gain > 0)] = 1
    return label, stored_gain


def candidate_thresholds(scores):
    values = _finite_vector(scores, 'calibration routing scores')
    if len(values) == 0:
        raise ValueError('calibration routing scores are empty')
    quantiles = np.quantile(values, np.linspace(0, 1, 101))
    return np.unique(np.concatenate(([-np.inf], quantiles, [np.inf])))


def route_mask(scores, valid, direction, threshold):
    scores = _finite_vector(scores, 'routing scores')
    valid = np.asarray(valid, dtype=bool)
    if valid.shape != scores.shape:
        raise ValueError('valid mask does not align with routing scores')
    if direction == 'ge':
        selected = scores >= threshold
    elif direction == 'le':
        selected = scores <= threshold
    else:
        raise ValueError('routing direction must be ge or le')
    return valid & selected


def choose_calibration_candidate(candidates):
    if not candidates:
        raise ValueError('calibration candidate list is empty')

    def key(candidate):
        direction = candidate['direction']
        threshold = float(candidate['threshold'])
        if direction not in ('ge', 'le'):
            raise ValueError('unknown calibration direction')
        safe_threshold = -threshold if direction == 'ge' else threshold
        final_direction = 0 if direction == 'ge' else 1
        return (
            -float(candidate['ap_3d_moderate']),
            int(candidate['routed_count']),
            float(candidate['bev_delta_abs']),
            final_direction,
            safe_threshold,
        )

    return min(candidates, key=key)


def logistic_probability(features, mean, scale, coefficient, intercept):
    features = np.asarray(features, dtype=np.float64)
    mean = np.asarray(mean, dtype=np.float64)
    scale = np.asarray(scale, dtype=np.float64)
    coefficient = np.asarray(coefficient, dtype=np.float64)
    if features.ndim != 2 or features.shape[1] != len(FEATURE_NAMES):
        raise ValueError('Logistic features have the wrong shape')
    if mean.shape != (len(FEATURE_NAMES),) or scale.shape != mean.shape:
        raise ValueError('Scaler parameters have the wrong shape')
    if coefficient.shape != mean.shape or np.any(scale <= 0):
        raise ValueError('Logistic parameters have the wrong shape')
    logits = ((features - mean) / scale) @ coefficient + float(intercept)
    return inference_scores(logits, False)


def policy_features(features, valid):
    features = np.asarray(features, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    if features.shape != valid.shape + (len(FEATURE_NAMES),):
        raise ValueError('policy feature tensor does not align with valid mask')
    if not np.isfinite(features[valid]).all():
        raise ValueError('valid policy features must be finite')
    safe = features.copy()
    safe[~valid] = 0.0
    return safe


def decide_v6p1(seed_results):
    if len(seed_results) != 2 or {row.get('seed') for row in seed_results} != {1024, 2048}:
        raise ValueError('V6-P1 decision requires seeds 1024 and 2048')
    primary = [row['logistic'] for row in seed_results]
    safe = all(
        row['delta_3d_hard'] >= -.2 and row['delta_bev_moderate'] >= -.2
        for row in primary
    )
    positive = [row['delta_3d_moderate'] > 0 for row in primary]
    recovered = [row['recovery'] is not None and row['recovery'] >= .3 for row in primary]
    if safe and all(positive) and all(recovered):
        outcome = 'strong_go'
    elif safe and all(positive) and sum(recovered) == 1:
        outcome = 'weak_go'
    else:
        outcome = 'no_go'
    return {'outcome': outcome, 'primary_model': 'logistic', 'safety_passed': safe}
