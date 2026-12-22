import numpy as np

from tools.experiments.v9.g0_virtual_attenuation import (
    ALPHAS,
    analyze_export,
    choose_optimal_alpha,
    cross_seed_decision,
)
from tools.experiments.v9.run_g0_virtual_attenuation import (
    capture_rng_state,
    restore_rng_state,
    scale_virtual_half,
)


GEOMETRY_NAMES = np.asarray([
    'log1p_virtual_count',
    'log1p_lidar_count',
    'virtual_lidar_centroid_xy_gap_m',
    'log1p_road_local_point_count',
    'road_nearest_point_xy_distance_m',
    'virtual_height_p10_m',
    'initial_bottom_abs_road_residual_m',
    'virtual_road_anomaly_ratio',
])


def synthetic_export():
    lidar = np.asarray([1, 2, 20, 30, 3, 25], dtype=np.float64)
    virtual = np.asarray([20, 18, 5, 4, 15, 5], dtype=np.float64)
    road = np.asarray([1, 2, 15, 20, 2, 18], dtype=np.float64)
    geometry = np.zeros((1, 6, len(GEOMETRY_NAMES)), dtype=np.float64)
    geometry[0, :, 0] = np.log1p(virtual)
    geometry[0, :, 1] = np.log1p(lidar)
    geometry[0, :, 3] = np.log1p(road)
    geometry[0, :, 4] = np.asarray([4, 3, .2, .1, 2, .2])
    baseline = np.asarray([.40, .45, .70, .75, .55, .72])
    iou = np.tile(baseline[:, None], (1, len(ALPHAS)))
    iou[0] = [.62, .60, .55, .48, .40]
    iou[1] = [.50, .55, .58, .51, .45]
    iou[2] = [.45, .55, .63, .68, .70]
    iou[3] = [.40, .52, .65, .72, .75]
    iou[4] = [.62, .61, .60, .58, .55]
    iou[5] = [.50, .58, .65, .70, .72]
    xy = 1.5 - iou
    return {
        'frame_id': np.asarray(['000001']),
        'valid': np.ones((1, 6), dtype=bool),
        'matched': np.ones((1, 6), dtype=bool),
        'geometry_features': geometry,
        'geometry_feature_names': GEOMETRY_NAMES,
        'iou_by_alpha': iou[None, :, :],
        'xy_error_by_alpha': xy[None, :, :],
        'fusion_pxy_gain': np.asarray([[.02, .03, -.02, -.03, .01, -.01]]),
        'difficulty': np.asarray([[1, 1, 1, 2, 2, 2]]),
        'distance': np.asarray([[50, 46, 20, 30, 48, 35]], dtype=np.float64),
        'alphas': ALPHAS,
    }


def test_scale_virtual_half_only_changes_first_half():
    import pytest
    torch = pytest.importorskip('torch')

    value = torch.tensor([[1., 2., 3., 4.]])
    scaled = scale_virtual_half((value,), .25)[0]
    assert torch.allclose(scaled, torch.tensor([[.25, .5, 3., 4.]]))
    assert torch.equal(value, torch.tensor([[1., 2., 3., 4.]]))
    assert scale_virtual_half((value,), 1.0)[0] is value


def test_optimal_alpha_tie_prefers_larger_alpha():
    _, optimal = choose_optimal_alpha(np.asarray([[.5, .5, .5, .5, .5]]))
    assert optimal.tolist() == [1.0]


def test_analysis_produces_four_tables_and_smoke_guard():
    result = analyze_export(synthetic_export(), 1024)
    assert result['status'] == 'smoke_only'
    assert result['decision'] == 'SMOKE_ONLY'
    assert len(result['response_by_group']) == 5
    assert len(result['support_bins']) == 4
    assert len(result['support_associations']) == 6
    assert result['headroom']['harmed_benefit_rate'] == 1.0
    assert result['headroom']['damage_0_7_count'] == 0


def test_cross_seed_refuses_smoke_results():
    first = analyze_export(synthetic_export(), 1024)
    second = analyze_export(synthetic_export(), 2048)
    assert cross_seed_decision([first, second])['decision'] == 'INCOMPLETE'


def test_rng_snapshot_restores_python_numpy_and_torch_streams():
    import random

    class FakeCuda(object):
        state = 17

        @classmethod
        def get_rng_state_all(cls):
            return [cls.state]

        @classmethod
        def set_rng_state_all(cls, state):
            cls.state = state[0]

    class FakeTorch(object):
        state = 23
        cuda = FakeCuda

        @classmethod
        def get_rng_state(cls):
            return cls.state

        @classmethod
        def set_rng_state(cls, state):
            cls.state = state

    random.seed(3)
    np.random.seed(5)
    state = capture_rng_state(FakeTorch)
    expected = (random.random(), np.random.rand())
    FakeTorch.state = 99
    FakeCuda.state = 101
    restore_rng_state(state, FakeTorch)
    actual = (random.random(), np.random.rand())
    assert actual == expected
    assert FakeTorch.state == 23
    assert FakeCuda.state == 17


