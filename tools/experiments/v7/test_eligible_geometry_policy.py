import numpy as np

from .diagnose_eligible_geometry_policy import (
    route_diagnostics, topk_eligibility)


def make_export():
    return {
        'frame_id': np.asarray(['a', 'b']),
        'valid': np.asarray([[1, 1, 1, 0], [1, 1, 1, 1]], dtype=bool),
        'matched': np.asarray([[1, 0, 1, 0], [0, 1, 1, 0]], dtype=bool),
        'gain': np.asarray([[.02, 0, -.02, 0], [0, .03, -.03, 0]]),
        'scores_f_inference': np.asarray([[.8, .9, .7, .95], [.1, .5, .4, .3]]),
        'proposal_scores': np.asarray([[8, 9, 7, 10], [1, 5, 4, 3]]),
    }


def test_topk_eligibility_is_per_frame_and_valid_only():
    export = make_export()
    eligible = topk_eligibility(export, ['a', 'b'], 'scores_f_inference', 2)
    np.testing.assert_array_equal(eligible, np.asarray([
        [1, 1, 0, 0],
        [0, 1, 1, 0],
    ], dtype=bool))


def test_route_diagnostics_reports_route_composition():
    export = make_export()
    eligible = topk_eligibility(export, ['a', 'b'], 'scores_f_inference', 2)
    route = np.asarray([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=bool)
    result = route_diagnostics(export, ['a', 'b'], eligible, route, .01)
    assert result['routed_count'] == 2
    assert result['matched_fraction_in_route'] == 1.0
    assert result['unmatched_fraction_in_route'] == 0.0
    assert result['harmed_recovery_rate'] == 1.0
    assert result['beneficial_damage_rate'] == 0.0
