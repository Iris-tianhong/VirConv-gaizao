import argparse
import importlib.util
import sys
from pathlib import Path
import numpy as np


def paint(points, probabilities, calib, mode):
    """Input Nx8: xyz, intensity, rgb, modality (1 virtual / 2 lidar)."""
    if points.ndim != 2 or points.shape[1] != 8 or not np.isin(points[:, -1], [1, 2]).all():
        raise ValueError('Expected Nx8 original VirConv points with modality 1/2')
    p = np.asarray(probabilities, dtype=np.float32)
    if p.ndim != 3 or p.shape[2] != 19 or not np.isfinite(p).all() or p.min() < 0 or p.max() > 1 or not np.allclose(p.sum(2), 1, atol=0.005):
        raise ValueError('Expected HxWx19 normalized Cityscapes trainId probabilities')
    channels = [0] if mode == 'road' else [0, 13, 11, 12, 18]
    reduced = p[:, :, channels]
    if mode == 'multi':
        reduced = np.concatenate([reduced, np.maximum(0, 1-reduced.sum(2, keepdims=True))], 2)
    features = np.zeros((len(points), reduced.shape[2]), np.float32)
    ids = np.flatnonzero(points[:, -1] == 1)
    uv, depth = calib.lidar_to_img(points[ids, :3])
    h, w = p.shape[:2]
    valid = np.isfinite(uv).all(1) & (depth > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    pixels = np.floor(uv[valid]).astype(np.int64)
    features[ids[valid]] = reduced[pixels[:, 1], pixels[:, 0]]
    # Keep modality last for dataset splitting; retain original channel 7 as well.
    return np.concatenate([points, features, points[:, -1:]], 1).astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description='Offline virtual-point semantic painting')
    parser.add_argument('--points', type=Path, required=True)
    parser.add_argument('--probabilities', type=Path, required=True)
    parser.add_argument('--calib', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--mode', choices=['road', 'multi'], required=True)
    args = parser.parse_args()
    calibration_path = next(
        (parent / 'pcdet/utils/calibration_kitti.py'
         for parent in Path(__file__).resolve().parents
         if (parent / 'pcdet/utils/calibration_kitti.py').is_file()), None)
    if calibration_path is None:
        raise FileNotFoundError('Cannot find pcdet/utils/calibration_kitti.py above this script')
    spec = importlib.util.spec_from_file_location('calibration', str(calibration_path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    args.output.mkdir(parents=True, exist_ok=True)
    files = sorted(args.points.glob('*.npy'))
    if not files:
        raise ValueError('No point files')
    for source in files:
        target = args.output / source.name
        if target.exists():
            raise FileExistsError(str(target))
        result = paint(np.load(str(source)), np.load(str(args.probabilities / source.name)), module.Calibration(str(args.calib / (source.stem + '.txt'))), args.mode)
        np.save(str(target), result)
        print(source.stem, result.shape)


if __name__ == '__main__':
    main()
