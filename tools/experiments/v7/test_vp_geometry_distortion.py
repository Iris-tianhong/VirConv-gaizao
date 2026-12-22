import numpy as np

from .diagnose_vp_geometry_distortion import (
    cross_seed_summary, group_name, local_coordinates, local_road_heights,
    proposal_features, scaled_box_mask,
)


def test_initial_box_local_coordinates_and_scaled_masks():
    box = np.asarray([10., 2., 1., 4., 2., 2., np.pi / 2])
    points = np.asarray([[10., 3., 1.], [8.9, 2., 1.], [10., 4.1, 1.]])
    local = local_coordinates(points, box)
    assert np.allclose(local[0], [1., 0., 0.], atol=1e-7)
    assert scaled_box_mask(points, box, 1.0).tolist() == [True, False, False]
    assert scaled_box_mask(points, box, 1.2).tolist() == [True, True, True]


def test_proposal_features_use_1p2_box_and_sources():
    box = np.asarray([10., 0., 0., 4., 2., 2., 0.])
    # Last column is the VirConv source tag: 1=VP, 2=real LiDAR.
    points = np.asarray([
        [10., 0., 0., 1.],
        [11., 0., 0., 1.],
        [12.1, 0., 0., 1.],  # shell: outside 1.0x but inside 1.2x
        [10., 0.5, 0., 2.],
        [11., 0.5, 0., 2.],
        [20., 0., 0., 1.],   # outside and must not affect the result
    ])
    heights = np.asarray([0.1, -0.3, 0.2, 0., 0., -10.])
    result = proposal_features(points, heights, box)
    assert result['vp_count'] == 3
    assert np.isclose(result['vp_shell_ratio'], 1. / 3.)
    assert np.isclose(result['vp_below_road_ratio'], 1. / 3.)
    assert result['vp_lidar_nn_median_m'] > 0
    assert result['vp_lidar_centroid_xy_gap_m'] > 0


def test_gain_groups_are_strict_at_threshold():
    assert group_name(0.011, 0.01) == 'H'
    assert group_name(-0.011, 0.01) == 'B'
    assert group_name(0.01, 0.01) == 'N'


def test_local_road_plane_uses_only_nearby_ground_points():
    ground = np.asarray([
        [0., 0., 1.], [1., 0., 3.], [0., 1., 4.],
        [1., 1., 6.], [.5, .2, 2.6], [.2, .5, 2.9],
        [100., 100., -999.],
    ])
    query = np.asarray([[.25, .25, 2.75], [.5, .5, 4.]])
    heights, count, used_local = local_road_heights(
        query, np.asarray([9., 9.]), ground, [0., 0.], radius=2.)
    assert used_local
    assert count == 6
    assert np.allclose(heights, [.5, .5], atol=1e-7)


def test_cross_seed_gate_requires_both_seeds_and_far_slices():
    feature_rows = []
    distance_rows = []
    for seed in ('s1', 's2'):
        for feature in (
                'vp_count', 'vp_mad_u_norm', 'vp_mad_v_norm',
                'vp_mad_z_norm', 'vp_shell_ratio', 'vp_mad_range_m',
                'vp_range_span90_m', 'vp_lidar_nn_median_m',
                'vp_lidar_nn_p90_m', 'vp_lidar_centroid_xy_gap_m',
                'vp_road_height_mad_m', 'vp_below_road_ratio'):
            feature_rows.append({
                'seed_name': seed, 'feature': feature,
                'auc_higher_predicts_harm': .62, 'direction_free_auc': .62,
                'direction': 'higher_is_harmful',
                'severe_direction_free_auc': .66,
                'spearman_with_xy_gain': .2,
                'quintile_harmed_rate_spearman': .9,
            })
            for distance in ('0-15m', '15-30m', '30-45m', '45m+'):
                distance_rows.append({
                    'seed_name': seed, 'feature': feature,
                    'distance_slice': distance,
                    'auc_higher_predicts_harm': .56,
                })
    result = cross_seed_summary(feature_rows, distance_rows, ['s1', 's2'])
    assert len(result) == 12
    assert all(row['passes_preregistered_gate'] for row in result)
