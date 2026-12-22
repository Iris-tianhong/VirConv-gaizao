"""Independent CPU timings: binning + required neighbor queries + selection."""
import time
import numpy as np
from .virtual_point_filter import original_bin_budget, neighbor_counts, select_points


def benchmark(virtual, real, seed, radius=0.6, real_weight=3., discard_rate=0.8,
              bin_num=10, max_distance=60., batch_size=256, repeats=5, warmups=1):
    if repeats < 1 or warmups < 0:
        raise ValueError('repeats >= 1 and warmups >= 0 required')
    names = ['random', 'density', 'weighted']
    samples, masks = [], {}
    for iteration in range(-warmups, repeats):
        # Rotate execution order to reduce systematic order effects.
        shift = (iteration + warmups) % 3
        for name in names[shift:] + names[:shift]:
            start = time.perf_counter()
            ids, quotas = original_bin_budget(virtual[:, 0], discard_rate, bin_num, max_distance)
            after_bins = time.perf_counter()
            nv = neighbor_counts(virtual, virtual, radius, batch_size) - 1 if name != 'random' else None
            after_virtual = time.perf_counter()
            if name == 'weighted':
                nl = neighbor_counts(virtual, real, radius, batch_size)
                scores = nv.astype(np.float64) + real_weight * nl
            else:
                scores = nv
            after_real = time.perf_counter()
            keep = select_points(ids, quotas, seed, scores)
            end = time.perf_counter()
            if name in masks and not np.array_equal(masks[name], keep):
                raise RuntimeError('Repeated runs changed the selected points')
            masks[name] = keep
            if iteration >= 0:
                samples.append(dict(strategy=name, repeat=iteration,
                                    binning_ms=1000*(after_bins-start),
                                    virtual_query_ms=1000*(after_virtual-after_bins),
                                    real_query_and_score_ms=1000*(after_real-after_virtual),
                                    selection_ms=1000*(end-after_real), total_ms=1000*(end-start)))
    summary = []
    for name in names:
        rows = [row for row in samples if row['strategy'] == name]
        total = np.array([row['total_ms'] for row in rows])
        record = dict(strategy=name, repeats=repeats, median_ms=float(np.median(total)),
                      min_ms=float(total.min()), max_ms=float(total.max()),
                      p90_ms=float(np.percentile(total, 90)))
        for field in ['binning_ms', 'virtual_query_ms', 'real_query_and_score_ms', 'selection_ms']:
            record['median_' + field] = float(np.median([row[field] for row in rows]))
        summary.append(record)
    return masks, samples, summary
