"""Exact validation ground-mask cache, independent of density score files."""
import hashlib
import inspect
import os
import tempfile
import time
from pathlib import Path
import numpy as np
from .ground_context import ground_mask

# Includes literal thresholds and implementation, so edits invalidate old masks.
ALGORITHM = hashlib.sha256(inspect.getsource(ground_mask).encode('utf-8')).hexdigest()
STATS = dict(hits=0, misses=0, seconds=0.)


def ground_cache_stats(reset=False):
    result = dict(STATS)
    if reset:
        STATS.update(hits=0, misses=0, seconds=0.)
    return result


def cached_ground_mask(virtual, real, cache_dir=None):
    start = time.perf_counter()
    virtual = np.ascontiguousarray(virtual[:, :3])
    real = np.ascontiguousarray(real[:, :3]) if real is not None else np.empty((0, 3))
    path = None
    if cache_dir:
        digest = hashlib.sha256(('ground-v1|' + ALGORITHM + '|' + np.__version__).encode())
        for array in (virtual, real):
            digest.update((array.dtype.str + str(array.shape)).encode())
            digest.update(array.tobytes())
        key = digest.hexdigest()
        path = Path(cache_dir)/'ground_masks'/key[:2]/(key+'.npz')
        if path.is_file():
            try:
                with np.load(str(path), allow_pickle=False) as data:
                    mask = data['mask']
                    checksum = str(data['sha256'])
                if (mask.shape != (len(virtual),) or mask.dtype != np.bool_ or
                        hashlib.sha256(mask.tobytes()).hexdigest() != checksum):
                    raise ValueError('mask validation failed')
            except Exception as exc:
                raise ValueError('Invalid ground cache; remove this file and retry: ' + str(path)) from exc
            STATS['hits'] += 1
            STATS['seconds'] += time.perf_counter() - start
            return mask
    mask = ground_mask(virtual, real)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix='ground_', suffix='.npz', dir=str(path.parent))
        try:
            with os.fdopen(fd, 'wb') as stream:
                np.savez(stream, mask=mask, sha256=np.array(hashlib.sha256(mask.tobytes()).hexdigest()))
            os.replace(temporary, str(path))
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
    STATS['misses'] += 1
    STATS['seconds'] += time.perf_counter() - start
    return mask
