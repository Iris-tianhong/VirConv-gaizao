"""Content-addressed exact density scores; no point coordinates/GT cached."""
import hashlib
import os
import tempfile
import time
from pathlib import Path
import numpy as np
import scipy
from .virtual_point_filter import neighbor_counts

STATS = dict(hits=0, misses=0, query_points=0, seconds=0.)


def cache_stats(reset=False):
    result = dict(STATS)
    if reset:
        STATS.update(hits=0, misses=0, query_points=0, seconds=0.)
    return result


def density_scores(xyz, query_mask, radius, cache_dir=None):
    start = time.perf_counter()
    xyz = np.ascontiguousarray(xyz)
    mask = np.ascontiguousarray(query_mask, dtype=np.bool_)
    if not mask.any():
        return np.zeros(len(xyz), dtype=np.int64)
    path = None
    if cache_dir:
        digest = hashlib.sha256()
        digest.update(('exact-sphere-v1|{}|{}|{}|{}'.format(xyz.dtype.str, xyz.shape, float(radius).hex(), scipy.__version__)).encode())
        digest.update(xyz.tobytes())
        digest.update(mask.tobytes())
        key = digest.hexdigest()
        path = Path(cache_dir)/key[:2]/(key+'.npz')
        if path.is_file():
            with np.load(str(path), allow_pickle=False) as saved:
                scores = saved['scores']
                checksum = str(saved['sha256'])
            if (scores.shape != (len(xyz),) or scores.dtype != np.int64 or np.any(scores < 0)
                    or hashlib.sha256(scores.tobytes()).hexdigest() != checksum):
                raise ValueError('Invalid density cache; remove this file and retry: ' + str(path))
            STATS['hits'] += 1
            STATS['seconds'] += time.perf_counter()-start
            return scores
    scores = np.zeros(len(xyz), dtype=np.int64)
    # All candidate points remain in the support tree, including untouched bins.
    scores[mask] = neighbor_counts(xyz[mask], xyz, radius)-1
    STATS['misses'] += 1
    STATS['query_points'] += int(mask.sum())
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix='density_', suffix='.npz', dir=str(path.parent))
        try:
            with os.fdopen(fd, 'wb') as stream:
                np.savez(stream, scores=scores, sha256=np.array(hashlib.sha256(scores.tobytes()).hexdigest()))
            os.replace(temporary, str(path))
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
    STATS['seconds'] += time.perf_counter()-start
    return scores
