import numpy as np

from .probe_objectness_routing_feasibility import (
    deterministic_negative_sample, proposal_features, task_labels)


def make_bundle():
    export = {
        'frame_id': np.asarray(['a', 'b']),
        'valid': np.asarray([[1, 1, 1], [1, 1, 0]], dtype=bool),
        'matched': np.asarray([[1, 0, 1], [0, 1, 0]], dtype=bool),
        'gain': np.asarray([[.02, np.nan, -.02], [np.nan, 0., np.nan]]),
        'scores_f_inference': np.asarray([[.9, .1, .8], [.2, .7, np.nan]]),
        'proposal_scores': np.asarray([[2., -2., 1.], [-1., .5, np.nan]]),
        'initial_rois': np.ones((2, 3, 7), dtype=np.float32),
    }
    return {'export': export, 'features': np.ones((2, 3, 8))}


def test_task_labels_keep_labels_out_of_inputs():
    export = make_bundle()['export']
    selected, labels = task_labels(export, ['a', 'b'], 'harmed_vs_unmatched', .01)
    assert int(selected.sum()) == 3
    np.testing.assert_array_equal(labels, np.asarray([1, 0, 0]))

    selected, labels = task_labels(export, ['a', 'b'], 'should_route_vs_all', .01)
    assert int(selected.sum()) == 5
    np.testing.assert_array_equal(labels, np.asarray([1, 0, 0, 0, 0]))


def test_proposal_features_have_expected_dimensions():
    result = proposal_features(make_bundle())
    assert result['scores_only'].shape == (2, 3, 2)
    assert result['scores_box'].shape == (2, 3, 11)
    assert result['scores_geometry'].shape == (2, 3, 10)
    assert result['scores_box_geometry'].shape == (2, 3, 19)


def test_negative_sampling_is_bounded_and_deterministic():
    labels = np.asarray([1, 0, 0, 0, 0, 0, 0])
    first = deterministic_negative_sample(labels, 2, 7)
    second = deterministic_negative_sample(labels, 2, 7)
    np.testing.assert_array_equal(first, second)
    assert len(first) == 3
    assert 0 in first
