import numpy as np

from .run_ap_critical_weighted_policy import critical_sample_weights


def test_crossing_weights_only_change_rescue_and_damage():
    export = {
        'frame_id': np.asarray(['a']),
        'valid': np.ones((1, 4), dtype=bool),
        'matched': np.asarray([[1, 1, 1, 0]], dtype=bool),
        'iou_f': np.asarray([[.69, .71, .80, np.nan]]),
        'iou_pxy': np.asarray([[.71, .69, .82, np.nan]]),
        'gain': np.asarray([[.02, -.02, .02, np.nan]]),
    }
    selected = export['valid'].copy()
    weights = critical_sample_weights(
        export, ['a'], selected, .7, .01, 5., 7.)
    np.testing.assert_array_equal(weights, np.asarray([5., 7., 1., 1.]))
