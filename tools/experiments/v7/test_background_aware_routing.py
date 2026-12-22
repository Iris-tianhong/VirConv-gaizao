import numpy as np

from .diagnose_background_aware_routing import fit_binary_probability


def test_binary_probability_returns_one_vector_per_matrix():
    train_x = np.asarray([[0.], [1.], [2.], [3.]])
    train_y = np.asarray([0, 0, 1, 1])
    outputs = fit_binary_probability(
        train_x, train_y, [train_x, np.asarray([[1.5]])], seed=3)
    assert len(outputs) == 2
    assert outputs[0].shape == (4,)
    assert outputs[1].shape == (1,)
    assert outputs[0][0] < outputs[0][-1]
