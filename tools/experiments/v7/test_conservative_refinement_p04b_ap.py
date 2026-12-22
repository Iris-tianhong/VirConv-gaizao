import json

import numpy as np
import pytest

from .run_conservative_refinement_p04b_ap import (
    FROZEN_LAMBDA, attenuated_boxes, build_route, calibrate_thresholds,
    decide_gate, validate_p04a,
)


def test_p04a_proof_must_freeze_only_lambda_075(tmpdir):
    path = str(tmpdir.join('summary.json'))
    with open(path, 'w') as handle:
        json.dump({'status': 'complete', 'intervention_supported': True,
                   'passed_lambdas': [0.75]}, handle)
    validate_p04a(path)
    with open(path, 'w') as handle:
        json.dump({'status': 'complete', 'intervention_supported': True,
                   'passed_lambdas': [0.5, 0.75]}, handle)
    with pytest.raises(ValueError, match='passed_lambdas'):
        validate_p04a(path)


def _bundle():
    frame_ids = np.asarray(['cal', 'held'])
    shape = (2, 80)
    distance = np.tile(np.repeat([10., 20., 35., 50.], 20), (2, 1))
    initial = np.zeros(shape + (7,), dtype=np.float32)
    initial[..., 0] = distance
    initial[..., 3:6] = 1.
    fusion = initial.copy()
    fusion[..., :2] += 1.
    return {'export': {
        'frame_id': frame_ids, 'valid': np.ones(shape, dtype=bool),
        'matched': np.ones(shape, dtype=bool), 'distance': distance,
        'initial_rois': initial, 'boxes_f': fusion,
    }}


def test_thresholds_calibration_only_and_route_uses_initial_distance():
    bundle = _bundle()
    counts = np.tile(np.arange(80, dtype=np.float64), (2, 1))
    thresholds, _ = calibrate_thresholds(bundle, counts, ['cal'])
    route = build_route(bundle, counts, thresholds, ['held'])
    assert not route[0].any()
    assert route[1].any()
    assert not route[1, 9]


def test_attenuation_changes_only_routed_xy():
    bundle = _bundle()
    export = bundle['export']
    route = np.zeros_like(export['valid'])
    route[1, 0] = True
    boxes = attenuated_boxes(export, route)
    expected = (export['initial_rois'][1, 0, :2]
                + FROZEN_LAMBDA * (export['boxes_f'][1, 0, :2]
                                   - export['initial_rois'][1, 0, :2]))
    assert np.allclose(boxes[1, 0, :2], expected)
    assert np.allclose(boxes[0], export['boxes_f'][0])
    assert np.array_equal(boxes[..., 2:], export['boxes_f'][..., 2:])


def _aggregate(seed, mod, hard):
    return {'seed_name': seed, 'moderate_mean': mod, 'hard_mean': hard}


def test_gate_strong_weak_and_no_go():
    strong_rows = [
        {'delta_3d_moderate': 0.1 if index < 8 else -0.01,
         'delta_3d_hard': 0.02}
        for index in range(10)
    ]
    strong = decide_gate(
        strong_rows, [_aggregate('s1', .1, .01), _aggregate('s2', .1, .01)])
    assert strong['decision'] == 'strong_pass'

    weak_rows = [
        {'delta_3d_moderate': .1 if index < 6 else -.01,
         'delta_3d_hard': -.01}
        for index in range(10)
    ]
    weak = decide_gate(
        weak_rows, [_aggregate('s1', .1, -.01), _aggregate('s2', .1, -.01)])
    assert weak['decision'] == 'weak_pass'

    failed = decide_gate(
        [{'delta_3d_moderate': -.1, 'delta_3d_hard': -.1}] * 10,
        [_aggregate('s1', -.1, -.1), _aggregate('s2', -.1, -.1)])
    assert failed['decision'] == 'no_go'
