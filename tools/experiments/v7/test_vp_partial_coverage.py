import numpy as np

from .diagnose_vp_partial_coverage import (
    FEATURE_NAMES, analyze, build_gate, coverage_features,
)


def test_coverage_features_distinguish_spread_from_one_sided_cluster():
    box = np.asarray([0., 0., 0., 4., 2., 2., 0.])
    spread = np.asarray([
        [-1.8, -.8, 0., 1.], [-1.8, .8, 0., 1.],
        [1.8, -.8, 0., 1.], [1.8, .8, 0., 1.],
        [0., 0., 0., 2.],
    ])
    cluster = np.asarray([
        [1.5, .7, 0., 1.], [1.6, .7, 0., 1.],
        [1.5, .8, 0., 1.], [1.6, .8, 0., 1.],
        [0., 0., 0., 2.],
    ])
    full = coverage_features(spread, box)
    partial = coverage_features(cluster, box)
    assert full['vp_count'] == partial['vp_count'] == 4
    assert full['vp_cover_u'] > partial['vp_cover_u']
    assert full['vp_grid_coverage'] > partial['vp_grid_coverage']
    assert full['vp_bias_xy'] < partial['vp_bias_xy']
    assert full['vp_lr_asymmetry'] < partial['vp_lr_asymmetry']
    assert full['vp_fb_asymmetry'] < partial['vp_fb_asymmetry']


def test_empty_vp_has_zero_coverage_and_undefined_bias():
    box = np.asarray([0., 0., 0., 4., 2., 2., 0.])
    lidar_only = np.asarray([[0., 0., 0., 2.]])
    result = coverage_features(lidar_only, box)
    assert result['vp_count'] == 0
    assert result['vp_grid_coverage'] == 0
    assert np.isnan(result['vp_bias_xy'])


def _synthetic_rows(seed):
    rows = []
    for distance in ('0-15m', '15-30m', '30-45m', '45m+'):
        for index in range(20):
            gain = .04 if index < 8 else (-.04 if index >= 12 else 0.)
            row = {
                'seed_name': seed, 'distance_slice': distance,
                'xy_gain': gain,
            }
            for feature in FEATURE_NAMES:
                row[feature] = float(index)
            rows.append(row)
    return rows


def test_analysis_and_gate_cover_two_seeds_and_far_slices():
    rows = _synthetic_rows('s1') + _synthetic_rows('s2')
    seeds, features, distances, quintiles, chains = analyze(rows, .01, .03)
    assert seeds == ['s1', 's2']
    assert len(features) == 2 * len(FEATURE_NAMES)
    assert len(distances) == 2 * 4 * len(FEATURE_NAMES)
    assert len(chains) == 2 * 5
    gates = build_gate(features, distances, seeds)
    assert len(gates) == len(FEATURE_NAMES)
    assert len(quintiles) == 2 * 5 * len(FEATURE_NAMES) * 5
