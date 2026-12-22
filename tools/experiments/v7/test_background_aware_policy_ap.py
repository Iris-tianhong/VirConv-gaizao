import numpy as np

from .run_background_aware_policy_ap import gain_diagnostics


def test_gain_diagnostics_ignores_unmatched_and_neutral():
    export = {
        'matched': np.asarray([[1, 1, 0, 1]], dtype=bool),
        'gain': np.asarray([[.02, -.03, .5, 0.]], dtype=np.float32),
    }
    route = np.ones((1, 4), dtype=bool)
    result = gain_diagnostics(export, route, .01)
    assert np.isclose(result['selected_positive_gain_sum'], .02)
    assert np.isclose(result['selected_negative_gain_sum'], -.03)
    assert np.isclose(result['selected_net_gain_sum'], -.01)
