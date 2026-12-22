"""Cache original-frame real LiDAR road points for VirConv-T experiment B."""
import argparse
import os
from pathlib import Path

import numpy as np
from PIL import Image

from tools.experiments.v12.build_road_grids import project


def road_points(xyz, probability, calib_path, image_shape):
    if probability.ndim != 3 or probability.shape != (*image_shape, 19):
        raise ValueError('Expected original-size H x W x 19 Cityscapes probabilities')
    road = probability[:, :, 0]
    if not np.isfinite(road).all() or np.any((road < 0) | (road > 1)):
        raise ValueError('Expected finite road probabilities in [0, 1]')
    uv, depth = project(xyz, calib_path)
    height, width = image_shape
    visible = ((depth > 0) & np.isfinite(uv).all(axis=1) & np.isfinite(xyz).all(axis=1)
               & (uv[:, 0] >= 0) & (uv[:, 0] < width)
               & (uv[:, 1] >= 0) & (uv[:, 1] < height))
    u, v = np.floor(uv[visible]).astype(np.int64).T
    scores = road[v, u].astype(np.float32)
    keep = scores >= 0.7
    return np.column_stack((xyz[visible][keep], scores[keep])).astype(np.float32, copy=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('split-root', 'probabilities', 'output'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--frame-list', type=Path, nargs='+', required=True)
    args = parser.parse_args()
    ids = sorted({fid for path in args.frame_list for fid in path.read_text().split()})
    if not ids or any(len(fid) != 6 or any(char not in '0123456789' for char in fid) for fid in ids):
        parser.error('Expected six-digit KITTI frame IDs')
    for fid in ids:
        for root, name in ((args.split_root, 'velodyne/' + fid + '.bin'),
                           (args.split_root, 'calib/' + fid + '.txt'),
                           (args.split_root, 'image_2/' + fid + '.png'),
                           (args.probabilities, fid + '.npy')):
            path = root / name
            if not path.is_file():
                raise FileNotFoundError(str(path))
    args.output.mkdir(parents=True, exist_ok=True)
    for frame_index, fid in enumerate(ids, 1):
        xyz = np.fromfile(str(args.split_root / 'velodyne' / (fid + '.bin')),
                          dtype=np.float32).reshape(-1, 4)[:, :3]
        with Image.open(str(args.split_root / 'image_2' / (fid + '.png'))) as image:
            shape = (image.height, image.width)
        probability = np.load(str(args.probabilities / (fid + '.npy')), mmap_mode='r', allow_pickle=False)
        points = road_points(xyz, probability, args.split_root / 'calib' / (fid + '.txt'), shape)
        path = args.output / (fid + '.npy')
        temporary = args.output / (fid + '.{}.tmp'.format(os.getpid()))
        try:
            with temporary.open('wb') as stream:
                np.save(stream, points, allow_pickle=False)
            os.replace(str(temporary), str(path))
        finally:
            if temporary.exists():
                temporary.unlink()
        if frame_index == 1 or frame_index % 100 == 0 or frame_index == len(ids):
            print('{}/{} {} road_points={}'.format(frame_index, len(ids), fid, len(points)), flush=True)


if __name__ == '__main__':
    main()
