"""Build one paired, train-only degradation bank for both generators."""
import hashlib
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from .mini_train import SEED, TRAIN_HASH

GRID = ((np.indices((6, 6, 6)).reshape(3, -1).T.astype(np.float32) + .5) / 6 - .5)
MAX_OBS = 30
N = len(GRID)


def make_pair(xyz, box, rng):
    # KITTI database points are translated by -center, but remain in LiDAR axes.
    # Remove a contiguous horizontal sector and retain a subset of elevation bands.
    p = xyz + box[:3]
    az = np.unwrap(np.arctan2(p[:, 1], p[:, 0]) - np.arctan2(box[1], box[0]))
    el = np.arctan2(p[:, 2], np.linalg.norm(p[:, :2], axis=1))
    bands = np.floor(np.rad2deg(el) / .4).astype(int)
    n = int(rng.randint(10, MAX_OBS+1))
    width = int(len(p)*rng.uniform(.45, .8))
    start = rng.randint(len(p)-width+1)
    pool = az.argsort()[start:start+width]
    levels = rng.permutation(np.unique(bands[pool]))
    end = max(1, len(levels)//3)
    while True:
        ids = pool[np.isin(bands[pool], levels[:end])]
        if len(ids) >= n:
            break
        end += 1
    seen = rng.choice(ids, n, replace=False)
    hidden = rng.choice(np.setdiff1d(np.arange(len(p)), seen), N-n, replace=False)
    # Perturb box coordinates so the model cannot assume a perfectly aligned crop.
    yaw = box[6] + rng.uniform(-.15, .15) + rng.randint(2)*np.pi
    c, s = np.cos(yaw), np.sin(yaw)
    size = box[3:6] * rng.uniform(.92, 1.08, 3)
    q = xyz[np.r_[seen, hidden]] @ np.array([[c,-s,0],[s,c,0],[0,0,1]])
    q = q/size + rng.uniform(-.06, .06, 3)
    # Both objectives require the same fixed correspondence for unordered XYZ.
    # Only supervision is permuted. No target-derived indices enter the encoder.
    _, perm = linear_sum_assignment(((GRID[:, None]-q[None])**2).sum(-1))
    obs = np.zeros((MAX_OBS, 3), np.float32)
    obs[:n] = q[:n]
    return obs, n, q[perm].astype(np.float32), perm >= n, size.astype(np.float32)


def build_pairs(root, ids, entries, smoke=False):
    if hashlib.sha256('\n'.join(ids).encode('ascii')).hexdigest() != TRAIN_HASH:
        raise ValueError('Expected fixed KITTI-mini training IDs')
    allowed = set(ids)
    rows, keys = [], []
    rng = np.random.RandomState(SEED)
    for item in sorted(entries, key=lambda a: (a['image_idx'], a['gt_idx'])):
        fid = item['image_idx']
        if fid not in allowed or item['name'] != 'Car' or Path(item['path']).name.split('_')[0] != fid:
            raise ValueError('Invalid mini Car entry')
        box = np.asarray(item['box3d_lidar'], dtype=np.float64)
        if not 0 < box[0] <= 30 or item['difficulty'] < 0 or item['num_points_in_gt'] < 256:
            continue
        xyz = np.fromfile(str(root/item['path']), dtype=np.float32).reshape(-1, 4)[:, :3]
        if len(xyz) != item['num_points_in_gt'] or not np.isfinite(xyz).all():
            raise ValueError('Invalid Car database file ' + item['path'])
        c, s = np.cos(box[6]), np.sin(box[6])
        local = xyz @ np.array([[c,-s,0],[s,c,0],[0,0,1]])
        xyz = xyz[(np.abs(local) <= box[3:6]/2+.002).all(1)]
        if len(xyz) < 256:
            continue
        for repeat in range(1 if smoke else 4):
            keys.append((fid, int(item['gt_idx']), repeat))
            rows.append(make_pair(xyz, box, rng))
        if smoke and len(rows) >= 96:
            break
    frames = sorted({k[0] for k in keys})
    if len(frames) < 2 or len(set(keys)) != len(keys):
        raise ValueError('Insufficient or duplicated dense cars')
    holdout = set(np.random.RandomState(SEED).permutation(frames)[:max(1, len(frames)//10)])
    bank = dict(zip(('obs','count','target','hidden','size'), map(np.stack, zip(*rows))))
    bank['test'] = np.array([k[0] in holdout for k in keys])
    bank['keys'] = np.array([(int(fid), idx, rep) for fid, idx, rep in keys], dtype=np.int32)
    return bank


def bank_report(bank):
    h = hashlib.sha256()
    for name in sorted(bank):
        h.update(bank[name].tobytes())
    test = bank['test']
    train_ids = set(bank['keys'][~test, 0])
    test_ids = set(bank['keys'][test, 0])
    if not train_ids or not test_ids or train_ids & test_ids:
        raise ValueError('Invalid generator split')
    return dict(sha256=h.hexdigest(), cars=len(np.unique(bank['keys'][:, :2], axis=0)),
                train_pairs=int((~test).sum()), holdout_pairs=int(test.sum()),
                train_frames=len(train_ids), holdout_frames=len(test_ids),
                min_points=int(bank['count'].min()), max_points=int(bank['count'].max()))
