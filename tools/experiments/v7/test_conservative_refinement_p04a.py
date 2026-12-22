import numpy as np
import pytest

from .run_conservative_refinement_p04a import (
    attenuate_xy, build_gate, calibrate_thresholds, load_export_with_metadata,
    support_class,
)


def test_attenuation_changes_only_fusion_xy():
    initial = np.asarray([0., 2., 1., 4., 2., 2., .1])
    fusion = np.asarray([2., 4., 3., 5., 3., 3., .2])
    result = attenuate_xy(initial, fusion, .5)
    assert np.allclose(result[:2], [1., 3.])
    assert np.allclose(result[2:], fusion[2:])
    assert np.allclose(attenuate_xy(initial, fusion, 0.)[:2], initial[:2])
    assert np.allclose(attenuate_xy(initial, fusion, 1.), fusion)


def test_calibration_thresholds_are_seed_and_distance_specific():
    rows = []
    for seed, offset in (('s1', 0.), ('s2', 100.)):
        for distance in ('0-15m', '15-30m', '30-45m', '45m+'):
            rows.extend({
                'seed_name': seed, 'frame_id': 'cal',
                'distance_slice': distance, 'vp_count': offset + value,
            } for value in range(100))
    result = calibrate_thresholds(rows, ['s1', 's2'], ['cal'])
    index = {(row['seed_name'], row['distance_slice']): row for row in result}
    assert np.isclose(index[('s1', '45m+')]['p20_vp_count'], 19.8)
    assert np.isclose(index[('s2', '45m+')]['p20_vp_count'], 119.8)
    assert support_class(10, 20, 80) == 'low'
    assert support_class(90, 20, 80) == 'high'
    assert support_class(50, 20, 80) == 'middle'


def test_export_loader_materializes_split_metadata(tmpdir):
    path = str(tmpdir.join('proposals.npz'))
    shape = (1, 1)
    np.savez(
        path,
        frame_id=np.asarray(['000001']), proposal_id=np.asarray([[0]]),
        valid=np.ones(shape, dtype=bool), matched=np.ones(shape, dtype=bool),
        gt_index=np.zeros(shape, dtype=np.int64), gain=np.zeros(shape),
        initial_rois=np.ones(shape + (7,)), boxes_f=np.ones(shape + (7,)),
        boxes_p=np.ones(shape + (7,)), scores_f_inference=np.ones(shape),
        proposal_scores=np.ones(shape), iou_f=np.ones(shape),
        iou_pxy=np.ones(shape), distance=np.ones(shape), seed=np.asarray(1024),
        split_sha256=np.asarray('abc123'),
    )
    result = load_export_with_metadata(path)
    assert str(result['split_sha256']) == 'abc123'

    broken = str(tmpdir.join('broken.npz'))
    with np.load(path, allow_pickle=False) as data:
        np.savez(broken, **{name: data[name] for name in data.files
                            if name != 'split_sha256'})
    with pytest.raises(KeyError, match='split_sha256'):
        load_export_with_metadata(broken)


def _metric(seed, support, distance, value, delta, net, small_reduction):
    return {
        'seed_name': seed, 'support_class': support,
        'distance_slice': distance, 'lambda': value,
        'median_delta_xy_error_m': delta,
        'mean_delta_xy_error_m': delta,
        'critical_net_count': net,
        'small_damage_rate_reduction': small_reduction,
    }


def test_gate_requires_same_lambda_two_seeds_far_and_support_specificity():
    rows = []
    for value in (0., .5, .75, 1.):
        for seed in ('s1', 's2'):
            for support in ('low', 'high'):
                for distance in ('all', '0-15m', '15-30m', '30-45m', '45m+'):
                    good = value == .75
                    delta = (-.1 if support == 'low' and good else
                             -.01 if support == 'high' and good else .1)
                    rows.append(_metric(
                        seed, support, distance, value, delta,
                        2 if good else -1, .05 if good else -.05))
    gates = build_gate(rows, ['s1', 's2'], [0., .5, .75, 1.])
    passed = [row['lambda'] for row in gates if row['passes_p04a_gate']]
    assert passed == [.75]
