"""Native-StVD-bin diversity sampling utilities."""
from __future__ import annotations
import hashlib
import numpy as np
from scipy.spatial import cKDTree
from .virtual_voxel_sampling import input_voxel_keys, occupied_keys

NATIVE_BINS = tuple(range(10))

def native_stvd_bin_for_keys(keys, point_cloud_range, voxel_size):
    x = np.asarray(point_cloud_range, dtype=np.float32)[0] + (np.asarray(keys)[:, 0] + .5) * np.asarray(voxel_size)[0]
    out = np.full(len(x), -1, dtype=np.int64)
    mid = (x >= 0) & (x < 54)
    out[mid] = np.floor(x[mid] / 6).astype(np.int64)
    out[x >= 54] = 9
    return out

def native_stvd_budgets(points, point_cloud_range, voxel_size):
    labels = native_stvd_bin_for_keys(occupied_keys(points, point_cloud_range, voxel_size), point_cloud_range, voxel_size)
    return {b: int((labels == b).sum()) for b in NATIVE_BINS}

def _rng(*parts):
    digest = hashlib.blake2b(':'.join(map(str, parts)).encode(), digest_size=8).digest()
    return np.random.default_rng(int.from_bytes(digest, 'little'))

def select_native_bin_voxels(virtual_points, point_cloud_range, voxel_size, budgets, strategy, coarse_size, seed, frame_id, branch_id):
    if strategy not in {'random_native_bin', 'diversity'}: raise ValueError('invalid V3 strategy')
    keys, valid = input_voxel_keys(virtual_points, point_cloud_range, voxel_size)
    groups = {}
    for i in np.flatnonzero(valid): groups.setdefault(tuple(keys[i]), []).append(int(i))
    unique = np.asarray(list(groups), dtype=np.int64) if groups else np.empty((0,3),dtype=np.int64)
    labels = native_stvd_bin_for_keys(unique, point_cloud_range, voxel_size)
    selected, selected_by, candidate_by, shortfall = [], {}, {}, {}
    for b in NATIVE_BINS:
        candidates = [tuple(k) for k in unique[labels == b]]; target = int(budgets[b]); candidate_by[b] = len(candidates)
        r = _rng(seed, frame_id, branch_id, b, coarse_size, strategy)
        if strategy == 'random_native_bin': chosen = [candidates[i] for i in r.choice(len(candidates), min(target,len(candidates)), replace=False)] if target else []
        else:
            cells = {}
            for key in candidates:
                center = np.asarray(point_cloud_range[:3]) + (np.asarray(key)+.5)*np.asarray(voxel_size)
                cells.setdefault(tuple(np.floor(center/coarse_size).astype(np.int64)), []).append(key)
            cell_order = list(cells); r.shuffle(cell_order)
            for c in cell_order: r.shuffle(cells[c])
            chosen=[]
            while len(chosen)<target:
                progressed=False
                for c in cell_order:
                    if cells[c] and len(chosen)<target: chosen.append(cells[c].pop()); progressed=True
                if not progressed: break
        selected += chosen; selected_by[b]=len(chosen); shortfall[b]=target-len(chosen)
    indices=np.concatenate([np.asarray(groups[k]) for k in selected]) if selected else np.empty(0,dtype=np.int64)
    selected_keys=np.asarray(selected,dtype=np.int64) if selected else np.empty((0,3),dtype=np.int64)
    centers=np.asarray(point_cloud_range[:3])+(selected_keys+.5)*np.asarray(voxel_size) if len(selected_keys) else np.empty((0,3))
    coarse=len({tuple(np.floor(p/coarse_size).astype(np.int64)) for p in centers})
    coverage=coarse/max(len(selected_keys),1); dnn=float(cKDTree(centers).query(centers,k=2)[0][:,1].mean()) if len(centers)>1 else 0.
    return {'points':virtual_points[indices], 'candidate_by_native_bin':candidate_by, 'selected_by_native_bin':selected_by, 'shortfall_by_native_bin':shortfall, 'coverage':coverage, 'collision_rate':1-coverage, 'dnn':dnn}
