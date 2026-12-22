import numpy as np

from .analyze_vp_count_p01 import (
    analyze, equal_frequency_quintiles, group_name,
)


def _rows(seed='s1', distance='30-45m'):
    return [
        {'seed_name': seed, 'frame_id': str(index),
         'distance_slice': distance, 'vp_count': float(index),
         'xy_gain': .02 if index < 4 else (-.02 if index > 7 else 0.)}
        for index in range(10)
    ]


def test_group_boundaries_are_strict():
    assert group_name(.011, .01) == 'H'
    assert group_name(-.011, .01) == 'B'
    assert group_name(.01, .01) == 'N'


def test_quintiles_show_low_support_harm_direction():
    result = equal_frequency_quintiles(_rows(), 's1', '30-45m', .01)
    assert len(result) == 5
    assert result[0]['harmed_rate'] == 1.
    assert result[-1]['harmed_rate'] == 0.
    assert result[-1]['beneficial_rate'] == 1.


def test_analysis_repeats_quintiles_inside_distance_slices():
    rows = _rows('s1', '30-45m') + _rows('s1', '45m+')
    _, groups, quintiles, trends = analyze(rows, .01)
    assert len(groups) == 9  # all plus two populated slices, three groups each
    labels = {(row['seed_name'], row['distance_slice']) for row in trends}
    assert labels == {('s1', 'all'), ('s1', '30-45m'), ('s1', '45m+')}
    assert all(np.isfinite(row['quintile_harmed_rate_spearman']) for row in trends)
    assert len(quintiles) == 15
