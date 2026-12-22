"""NumPy-only Patchwork++ feature preparation for P3B."""

from pathlib import Path

import numpy as np

from .road_relative_features_p3a import _fit_height_plane, road_features


ROAD_FEATURE_DIM = 4
DEFAULT_GROUND_MARKER = -12345.0


def load_patchwork_ground(path, num_features=4, source_points=None):
    """Load Patchwork++ output and return finite ground XYZ values.

    The project's NPZ format stores indices into the corresponding raw KITTI
    Velodyne frame rather than duplicating point coordinates.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError('Patchwork++ ground file not found: %s' % path)
    suffix = path.suffix.lower()
    if suffix == '.npz':
        archive = np.load(str(path), allow_pickle=False)
        try:
            keys = set(archive.files)
            for coordinate_key in ('ground_xyz', 'points', 'xyz'):
                if coordinate_key in keys:
                    points = np.asarray(archive[coordinate_key])
                    break
            else:
                if source_points is None:
                    raise ValueError(
                        '%s stores ground indices; source_points is required' % path)
                source = np.asarray(source_points)
                if source.ndim != 2 or source.shape[1] < 3:
                    raise ValueError('source_points must have shape (N, >=3)')
                if 'ground_idx' in keys:
                    indices = np.asarray(archive['ground_idx'], dtype=np.int64)
                    if indices.ndim != 1:
                        raise ValueError(
                            '%s ground_idx must be one-dimensional' % path)
                    if (len(indices) and (indices.min() < 0
                                          or indices.max() >= len(source))):
                        raise ValueError(
                            '%s ground_idx is incompatible with raw Velodyne count %d'
                            % (path, len(source)))
                    points = source[indices]
                elif 'ground_mask' in keys:
                    mask = np.asarray(archive['ground_mask'], dtype=bool)
                    if mask.ndim != 1 or len(mask) != len(source):
                        raise ValueError(
                            '%s ground_mask length does not match raw Velodyne count %d'
                            % (path, len(source)))
                    points = source[mask]
                else:
                    raise KeyError(
                        '%s has no ground_idx, ground_mask, or coordinate array'
                        % path)
        finally:
            archive.close()
    elif suffix == '.npy':
        points = np.load(str(path))
    elif suffix == '.txt':
        points = np.loadtxt(str(path), dtype=np.float32)
    elif suffix == '.bin':
        flat = np.fromfile(str(path), dtype=np.float32)
        width = int(num_features)
        if width < 3 or flat.size % width:
            raise ValueError(
                '%s contains %d floats, incompatible with GROUND_NUM_FEATURES=%d'
                % (path, flat.size, width))
        points = flat.reshape(-1, width)
    else:
        raise ValueError('unsupported Patchwork++ file extension: %s' % suffix)
    points = np.asarray(points, dtype=np.float32)
    if points.ndim == 1:
        points = points.reshape(1, -1)
    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError('%s must contain an (N, >=3) point array' % path)
    xyz = points[:, :3]
    return xyz[np.isfinite(xyz).all(axis=1)]


def append_ground_markers(points, ground_xyz, marker=DEFAULT_GROUND_MARKER):
    """Append temporary road points that follow the exact scene augmentation."""
    points = np.asarray(points, dtype=np.float32)
    ground = np.asarray(ground_xyz, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] < 4:
        raise ValueError('multimodal points must have shape (N, >=4)')
    if ground.ndim != 2 or ground.shape[1] < 3:
        raise ValueError('ground_xyz must have shape (N, >=3)')
    tagged = np.zeros((len(ground), points.shape[1]), dtype=np.float32)
    tagged[:, :3] = ground[:, :3]
    tagged[:, 3] = float(marker)
    tagged[:, -1] = 2.0
    return np.concatenate((points, tagged), axis=0)


def split_ground_markers(lidar_points, marker=DEFAULT_GROUND_MARKER):
    """Remove temporary road points before voxelization."""
    points = np.asarray(lidar_points)
    if points.ndim != 2 or points.shape[1] < 4:
        raise ValueError('lidar_points must have shape (N, >=4)')
    ground_mask = points[:, 3] == float(marker)
    return points[~ground_mask], points[ground_mask, :3]


def patchwork_road_features(points_xyz, ground_xyz, local_radius=5.0,
                            local_min_points=6, quality_count=32,
                            quality_rmse_scale=0.15,
                            height_clip=(-3.0, 5.0),
                            max_tilt_degrees=20.0):
    """Compute [road height, slope x, slope y, quality] from ground points."""
    ground = np.asarray(ground_xyz, dtype=np.float32)
    model = None
    if len(ground) >= 3:
        try:
            coefficients, rmse = _fit_height_plane(ground[:, :3])
            max_slope = np.tan(np.deg2rad(float(max_tilt_degrees)))
            if (np.isfinite(coefficients).all()
                    and np.linalg.norm(coefficients[:2]) <= max_slope):
                model = {
                    'coefficients': coefficients,
                    'rmse': float(rmse),
                    'count': int(len(ground)),
                }
        except np.linalg.LinAlgError:
            model = None
    features = road_features(
        points_xyz, model, ground[:, :3], local_radius=local_radius,
        local_min_points=local_min_points, quality_count=quality_count,
        quality_rmse_scale=quality_rmse_scale, height_clip=height_clip,
        max_tilt_degrees=max_tilt_degrees)
    return features[:, :ROAD_FEATURE_DIM], model is not None
