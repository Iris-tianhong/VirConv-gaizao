import numpy as np

from .run_multisplit_d4_robustness import (
    aggregate, make_frame_split, paired_advantage)


def test_split_is_deterministic_disjoint_and_seed_dependent():
    frames = ['%06d' % index for index in range(3769)]
    first = make_frame_split(frames, 20260829)
    repeated = make_frame_split(list(reversed(frames)), 20260829)
    other = make_frame_split(frames, 20260830)
    assert first == repeated
    assert first != other
    combined = first['explore_train'] + first['calibration'] + first['held_out']
    assert len(combined) == len(set(combined)) == 3769


def test_aggregate_and_paired_advantage():
    rows = []
    for split_seed, base, weighted in ((1, -.1, .2), (2, .1, .3)):
        for policy, moderate in (
                ('d4_gain_unweighted', base),
                ('d4_gain_critical_weighted', weighted)):
            rows.append({
                'split_seed': split_seed, 'train_seed': 1, 'test_seed': 2,
                'policy': policy, 'delta_3d_moderate': moderate,
                'delta_3d_hard': moderate / 2, 'rescue_recall': .2,
                'damage_rate': .1,
            })
    summary = aggregate(rows)
    assert len(summary) == 2
    weighted_summary = next(
        item for item in summary
        if item['policy'] == 'd4_gain_critical_weighted')
    assert weighted_summary['moderate_positive_splits'] == 2
    pairs, paired = paired_advantage(rows)
    assert len(pairs) == 2
    assert paired['moderate_weighted_better_count'] == 2
    assert np.isclose(paired['moderate_advantage_mean'], .25)
