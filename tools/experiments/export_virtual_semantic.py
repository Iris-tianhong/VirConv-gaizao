"""Cache virtual-point road/car probabilities and RGB in original KITTI image coordinates."""
import argparse
import os
from pathlib import Path

import numpy as np
from PIL import Image

from pcdet.utils.virtual_semantic import PIXEL_CHANNELS, PIXEL_STRIDE
from tools.experiments.v12.build_road_grids import project


def semantic_pixels(points, probability, image, calib_path):
    height, width = image.shape[:2]
    if probability.ndim != 3 or probability.shape != (height, width, 19):
        raise ValueError('Expected original-size H x W x 19 Cityscapes probabilities')
    if points.ndim != 2 or points.shape[1] != 8 or not np.isin(points[:, 7], (1, 2)).all():
        raise ValueError('Expected original eight-column VirConv points with modality 1/2')

    virtual = points[points[:, 7] == 1].astype(np.float32)
    uv, depth = project(virtual[:, :3], calib_path)
    uv = np.rint(uv)
    valid = ((depth > 0) & np.isfinite(uv).all(axis=1)
             & (uv[:, 0] >= 0) & (uv[:, 0] < width)
             & (uv[:, 1] >= 0) & (uv[:, 1] < height))
    u, v = uv[valid].astype(np.int64).T
    rgb = image[v, u]
    match = (np.abs(virtual[valid, 4:7] * 3 - rgb).max(axis=1) <= 0.15)
    u, v, rgb = u[match], v[match], rgb[match]

    # A pixel contributes once even if several points reproject to it.
    _, first = np.unique(v * width + u, return_index=True)
    u, v, rgb = u[first], v[first], rgb[first]
    road = probability[v, u, 0].astype(np.float32)
    car = probability[v, u, 13].astype(np.float32)
    if (not np.isfinite(road).all() or not np.isfinite(car).all()
            or np.any((road < 0) | (car < 0) | (road + car > 1.001))):
        raise ValueError('Invalid road/car probabilities')

    shape = ((height + PIXEL_STRIDE - 1) // PIXEL_STRIDE,
             (width + PIXEL_STRIDE - 1) // PIXEL_STRIDE)
    result = np.zeros((*shape, PIXEL_CHANNELS), dtype=np.float32)
    np.add.at(result, (v // PIXEL_STRIDE, u // PIXEL_STRIDE),
              np.column_stack((np.ones(len(u)), road, car, rgb / 255.0)))
    return result.astype(np.float16), len(virtual), int(match.sum()), len(u)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('split-root', 'probabilities', 'output'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--frame-list', type=Path, nargs='+', required=True)
    args = parser.parse_args()
    ids = sorted({fid for path in args.frame_list for fid in path.read_text().split()})
    if not ids or any(len(fid) != 6 or any(char not in '0123456789' for char in fid) for fid in ids):
        parser.error('Expected six-digit KITTI frame IDs')

    def inputs(fid):
        return (args.split_root / 'velodyne_depth' / (fid + '.npy'),
                args.probabilities / (fid + '.npy'),
                args.split_root / 'image_2' / (fid + '.png'),
                args.split_root / 'calib' / (fid + '.txt'))

    for fid in ids:
        for path in inputs(fid):
            if not path.is_file():
                raise FileNotFoundError(str(path))
    args.output.mkdir(parents=True, exist_ok=True)
    totals = np.zeros(3, dtype=np.int64)
    for index, fid in enumerate(ids, 1):
        points_path, probability_path, image_path, calib_path = inputs(fid)
        with Image.open(str(image_path)) as image:
            rgb = np.asarray(image.convert('RGB'))
        points = np.load(str(points_path), mmap_mode='r', allow_pickle=False)
        probability = np.load(str(probability_path), mmap_mode='r', allow_pickle=False)
        pixels, virtual, matched, unique = semantic_pixels(points, probability, rgb, calib_path)
        totals += (virtual, matched, unique)
        target = args.output / (fid + '.npy')
        temporary = args.output / (fid + '.{}.tmp'.format(os.getpid()))
        try:
            with temporary.open('wb') as stream:
                np.save(stream, pixels, allow_pickle=False)
            os.replace(str(temporary), str(target))
        finally:
            if temporary.exists():
                temporary.unlink()
        if index == 1 or index % 100 == 0 or index == len(ids):
            print('{}/{} {} matched={}/{} unique={}'.format(index, len(ids), fid, matched, virtual, unique), flush=True)
    print('Total virtual={} RGB-matched={} unique={}'.format(*totals), flush=True)


if __name__ == '__main__':
    main()
