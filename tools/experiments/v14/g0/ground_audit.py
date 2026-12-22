"""Offline G0 on Visualization's eval rotation_2 records (KITTI VirConv-T)."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

LOW = np.array([0, -40, -3])
HIGH = np.array([70.4, 40, 1])


def fit_labels(xyz, boxes):
    keep = np.ones(len(xyz), bool)
    for x, y, _, length, width, _, yaw in boxes:
        dx, dy = xyz[:, 0] - x, xyz[:, 1] - y
        u = dx * np.cos(yaw) + dy * np.sin(yaw)
        v = -dx * np.sin(yaw) + dy * np.cos(yaw)
        keep &= (abs(u) > length / 2 + .2) | (abs(v) > width / 2 + .2)
    pts = xyz[keep]
    size = np.where(pts[:, 0] < 30, 1, 2)
    keys = np.column_stack((size, np.floor(pts[:, :2] / size[:, None])))
    _, group = np.unique(keys, axis=0, return_inverse=True)
    result, residual = [], []
    chunks = np.split(np.argsort(group), np.cumsum(np.bincount(group))[:-1])
    passed = 0
    for ids in chunks:
        if len(ids) < 8:
            continue
        p = pts[ids]
        a = np.column_stack((p[:, :2], np.ones(len(p))))
        def fit(mask):
            coef, _, rank, _ = np.linalg.lstsq(a[mask], p[mask, 2], rcond=None)
            return coef, rank
        coef, rank = fit(slice(None))
        err = abs(a @ coef - p[:, 2])
        inlier = err <= max(.04, 2.5 * np.median(err))
        if rank < 3 or inlier.sum() < 8:
            continue
        coef, rank = fit(inlier)
        err = abs(a @ coef - p[:, 2])
        valid = err <= .08
        if rank == 3 and np.linalg.norm(coef[:2]) <= np.tan(np.deg2rad(20)) and np.median(err) <= .08 and valid.sum() >= 8:
            passed += 1
            result.extend(p[valid])
            residual.extend(err[valid])
    return np.asarray(result, np.float32).reshape(-1, 3), np.asarray(residual), passed, len(np.unique(group))


def conv3_grid(points):
    # XY projection commutes with these two 3x3x3 stride-2 downsamplings.
    p = points[((points >= LOW) & (points < HIGH)).all(1)]
    vox = np.floor((p - LOW) / .05).astype(int)
    if len(np.unique(vox, axis=0)) >= 40000:
        raise ValueError('eval voxel cap reached; explicit voxelization required')
    grid = np.zeros((1408, 1600), bool)
    grid[vox[:, 0], vox[:, 1]] = True
    for _ in range(2):
        padded = np.pad(grid, 1)
        grid = np.logical_or.reduce([padded[i:i+grid.shape[0]:2, j:j+grid.shape[1]:2]
                                     for i in range(3) for j in range(3)])
    return grid


def support(points, ground):
    grid = conv3_grid(points)
    cell = np.floor((ground[:, :2] - LOW[:2]) / .2).astype(int)
    inside = ((cell >= 0) & (cell < grid.shape)).all(1)
    out = np.zeros(len(cell), bool)
    out[inside] = grid[tuple(cell[inside].T)]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--viewer', type=Path, default=Path('E:/litianhong/Visualization'))
    parser.add_argument('--training', type=Path, default=Path('E:/litianhong/kitti/training'))
    parser.add_argument('--out', type=Path, default=Path('output/g0'))
    args = parser.parse_args()
    sys.path.insert(0, str(args.viewer))
    from data_loader import calibration, labels
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in sorted((args.viewer/'demo/traces/eval').glob('*/input_points.npz')):
        with np.load(path) as trace:
            meta = json.loads(str(trace['metadata']))
            if meta['branch'] != 'virtual/rotation_2' or meta['training']:
                continue
            virtual = trace['output_points'][:, :3]
        fid = meta['frame_id']
        base = args.training
        raw = np.fromfile(base/'velodyne'/f'{fid}.bin', np.float32).reshape(-1, 4)[:, :3]
        with np.load(base/'ground_patchworkpp'/f'{fid}.npz') as data:
            xyz = raw[data['ground_mask']]
        calib = calibration(base/'calib'/f'{fid}.txt')
        rect = calib.lidar_to_rect(xyz)
        uv, depth = calib.rect_to_img(rect)
        with Image.open(base/'image_2'/f'{fid}.png') as im:
            visible = ((uv >= 0) & (uv < im.size)).all(1) & (depth > 0)
        label = base/'label_2'/f'{fid}.txt'
        if not label.is_file():
            raise FileNotFoundError(label)
        boxes = labels(label, calib)[0]
        g, err, passed, patches = fit_labels(xyz[visible & ((xyz >= LOW) & (xyz < HIGH)).all(1)], boxes)
        # rotation_2 has unit scale and a Y flip. Verify the record against raw virtual XYZ.
        flip = np.array([1,-1,1], np.float32)
        disk = np.load(args.viewer/'demo/frames'/fid/'virtual_points.npy')[:, :3]
        def records(p):
            return np.ascontiguousarray(p, np.float32).view('V12').ravel()
        if not np.isin(records(virtual * flip), records(disk)).all():
            raise ValueError('unaligned capture: ' + fid)
        hits = support(virtual, g * flip)
        np.savez_compressed(args.out/f'{fid}.npz', xyz=g, residual_m=err, conv3_supported=hits)
        row = dict(frame=fid, points=len(g), accepted=passed, occupied_patches=patches,
                   supported=int(hits.sum()), median_residual_m=np.median(err) if len(err) else None)
        for lo, hi in [(0,30),(30,50),(50,71)]:
            mask = (g[:,0]>=lo) & (g[:,0]<hi)
            row[f'n_{lo}']=mask.sum()
            row[f'supported_{lo}']=hits[mask].sum()
        rows.append(row)
    if not rows:
        raise ValueError('No matching evaluation traces')
    with (args.out/'frames.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
