import numpy as np

from .export_all_proposal_vp_count_1p2 import count_virtual_points


def test_count_uses_exact_1p2_box_and_virtual_tag_only():
    box = np.asarray([0., 0., 0., 4., 2., 2., 0.])
    points = np.asarray([
        [0., 0., 0., 1.],
        [2.39, 0., 0., 1.],
        [2.41, 0., 0., 1.],
        [0., 0., 0., 2.],
    ])
    assert count_virtual_points(points, box) == 2
