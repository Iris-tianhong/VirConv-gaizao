import numpy as np

from .probe_ap_critical_ablation import crossing_masks, feature_sets, task_labels


def make_bundle():
    export = {
        'frame_id': np.asarray(['a']),
        'valid': np.ones((1, 4), dtype=bool),
        'matched': np.asarray([[1, 1, 1, 0]], dtype=bool),
        'iou_f': np.asarray([[.69, .71, .80, np.nan]]),
        'iou_pxy': np.asarray([[.71, .69, .82, np.nan]]),
        'gain': np.asarray([[.02, -.02, .02, np.nan]]),
        'scores_f_inference': np.ones((1, 4)),
        'proposal_scores': np.ones((1, 4)),
        'initial_rois': np.ones((1, 4, 7)),
    }
    return {'export': export, 'features': np.ones((1, 4, 8))}


def test_crossing_categories_are_disjoint():
    masks = crossing_masks(make_bundle()['export'], ['a'], .7, .01)
    assert int(masks['rescue'].sum()) == 1
    assert int(masks['damage'].sum()) == 1
    assert int(masks['safe'].sum()) == 1
    assert int(masks['irrelevant'].sum()) == 0


def test_critical_vs_all_uses_unmatched_as_negative():
    selected, labels, _ = task_labels(
        make_bundle()['export'], ['a'], 'critical_rescue_vs_all', .7, .01)
    assert int(selected.sum()) == 4
    np.testing.assert_array_equal(labels, np.asarray([1, 0, 0, 0]))


def test_feature_ablation_dimensions_are_monotonic():
    result = feature_sets(make_bundle())
    dimensions = [matrix.shape[-1] for matrix in result.values()]
    assert dimensions == [1, 2, 5, 11, 13, 14, 16, 19]
