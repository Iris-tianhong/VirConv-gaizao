"""Populate then verify exact validation density caches using the native loader."""
import json
import time
from pathlib import Path
from .density_cache import cache_stats
from .ground_cache import ground_cache_stats


def prepare_cache(loader, output_dir, logger, progress=lambda values, **kwargs: values):
    path = Path(output_dir)/'cache_preparation.json'
    report = dict(status='running', expected_frames=len(loader.dataset), passes=[])
    path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    for phase in ['populate', 'verify']:
        cache_stats(reset=True)
        ground_cache_stats(reset=True)
        start = time.perf_counter()
        seen = set()
        for batch in progress(loader, desc='density cache '+phase):
            for frame in batch['frame_id']:
                frame = str(frame)
                if frame in seen:
                    raise RuntimeError('Duplicate validation frame: '+frame)
                seen.add(frame)
        stats = cache_stats()
        entry = dict(phase=phase, frames=len(seen), ground_cache=ground_cache_stats(), **stats)
        # cache_stats seconds is density-only; distinguish it from wall time.
        entry['wall_seconds'] = time.perf_counter()-start
        report['passes'].append(entry)
        path.write_text(json.dumps(report, indent=2), encoding='utf-8')
        if len(seen) != len(loader.dataset):
            raise RuntimeError('Validation loader did not cover the entire dataset')
        if phase == 'verify' and (stats['misses'] or entry['ground_cache']['misses']):
            raise RuntimeError('Verification had cache misses; inputs were not stable across passes')
        logger.info('Density cache %s: %s', phase, entry)
    report['status'] = 'complete'
    path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report
