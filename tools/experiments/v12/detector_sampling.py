"""Opt-in input-point sampling at the detector's existing discard stage.

Coordinates are CURRENT augmented/TTA coordinates, not raw camera distance.
GT, labels and real points are never inputs to this pure-density sampler.
"""
import numpy as np
from .virtual_point_filter import original_bin_budget, select_points, capped_quotas
from .density_cache import density_scores


def sample_for_detector(points, point_range, discard_rate, strategy, radius=0.6, seed=None, cache_dir=None, real_points=None, road_context=None):
    if strategy not in ('random_far50', 'density_far50', 'density_20_40_60', 'density_ground10', 'density_road_mix'):
        raise ValueError('Unknown virtual sampling strategy: ' + str(strategy))
    bounds = np.asarray(point_range)
    if bounds.shape != (6,) or not np.isfinite(bounds).all() or np.any(bounds[3:] <= bounds[:3]) or bounds[0] < 0:
        raise ValueError('Invalid point range')
    if points.ndim != 2 or points.shape[1] < 3 or not np.isfinite(points[:, :3]).all():
        raise ValueError('Invalid virtual XYZ')
    if radius <= 0 or not np.isfinite(radius):
        raise ValueError('radius must be finite and positive')
    valid = ((points[:, :3] >= bounds[:3]) & (points[:, :3] < bounds[3:])).all(axis=1)
    candidates = points[valid]
    bins, original = original_bin_budget(candidates[:, 0], discard_rate, bin_num=10)
    quotas = capped_quotas(bins, original, .5)
    if strategy in ('density_20_40_60', 'density_ground10'):
        counts = np.bincount(bins, minlength=10)
        # Exact integer floors: bins 0..3 / 4..7 / 8..9.
        quotas = counts * np.array([20]*4 + [40]*4 + [60]*2) // 100
    # Both new strategies advance the parent RNG identically once per call.
    # Train RNG varies naturally; mini entry resets eval RNG each epoch.
    if seed is None:
        seed = int(np.random.randint(0, 2147483647))
    scores = None
    if strategy in ('density_far50', 'density_20_40_60', 'density_ground10', 'density_road_mix'):
        counts = np.bincount(bins, minlength=len(quotas))
        needs_query = ((quotas > 0) & (quotas < counts))[bins]
        scores = density_scores(candidates[:, :3], needs_query, radius, cache_dir)
    keep = select_points(bins, quotas, seed, scores)
    if strategy == 'density_ground10':
        from .ground_context import select_with_ground
        from .ground_cache import cached_ground_mask
        ground = cached_ground_mask(candidates[:, :3], real_points, cache_dir)
        keep = select_with_ground(candidates[:, :3], bins, quotas, scores, seed, ground)
    if strategy == 'density_road_mix':
        from .road_sampling import road_region as classify_road, mixed_select
        road_region = classify_road(candidates[:, :3], road_context)
        keep = mixed_select(bins, quotas, scores, seed, road_region)
    return candidates[keep]
