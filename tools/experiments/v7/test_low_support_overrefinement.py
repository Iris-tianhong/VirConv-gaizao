import numpy as np

from .diagnose_low_support_overrefinement import (
    analyze, correction_metrics, mechanism_gate,
)


def test_correction_metrics_identify_ideal_overshoot_and_lateral_motion():
    initial = [0., 0.]
    gt = [1., 0.]
    ideal = correction_metrics(initial, [1., 0.], gt)
    assert np.isclose(ideal['ratio'], 1.)
    assert np.isclose(ideal['cosine'], 1.)
    assert np.isclose(ideal['projection'], 1.)
    assert np.isclose(ideal['lateral_m'], 0.)

    overshoot = correction_metrics(initial, [2., 0.], gt)
    assert overshoot['overshoot'] == 1.
    assert np.isclose(overshoot['projection_abs_error'], 1.)

    wrong = correction_metrics(initial, [-1., 1.], gt)
    assert wrong['wrong_direction'] == 1.
    assert np.isclose(wrong['projection'], -1.)
    assert np.isclose(wrong['lateral_m'], 1.)


def test_small_needed_metrics_avoid_unstable_ratios():
    result = correction_metrics([0., 0.], [1., 0.], [.1, 0.], min_needed=.2)
    assert np.isclose(result['move_m'], 1.)
    assert np.isnan(result['ratio'])
    assert np.isnan(result['cosine'])
    assert np.isnan(result['projection'])


def _synthetic_rows(seed):
    rows = []
    for distance in ('0-15m', '15-30m', '30-45m', '45m+'):
        for index in range(20):
            support = float(index + 1)
            low = 20. - support
            row = {
                'seed_name': seed, 'distance_slice': distance,
                'vp_count': support, 'xy_gain': .02 if index < 8 else -.02,
                'needed_xy_m': .5, 'small_needed': False,
                'f_iou_change_from_initial': 0., 'p_iou_change_from_initial': 0.,
            }
            for branch, scale in (('f', 1.), ('p', .25)):
                row.update({
                    branch + '_move_m': 1., branch + '_ratio': 1.,
                    branch + '_projection': 1.,
                    branch + '_projection_abs_error': scale * low,
                    branch + '_cosine': -scale * low,
                    branch + '_lateral_m': scale * low,
                    branch + '_wrong_direction': 0.,
                    branch + '_overshoot': 0.,
                    branch + '_under_correction': 0.,
                })
            rows.append(row)
    return rows


def test_analysis_and_gate_require_fusion_stronger_than_p():
    rows = _synthetic_rows('s1') + _synthetic_rows('s2')
    seeds, quintiles, trends, small = analyze(rows, .01)
    assert seeds == ['s1', 's2']
    assert len(trends) == 10
    assert len(quintiles) == 50
    assert not small
    gates = mechanism_gate(trends, seeds)
    assert all(row['passes_directional_gate'] for row in gates)
