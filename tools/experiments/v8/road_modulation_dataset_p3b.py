"""Runtime-only KITTI dataset for frozen VP road modulation (P3B)."""

from pathlib import Path

import numpy as np

from pcdet.datasets.kitti.kitti_dataset_mm import KittiDatasetMM
from pcdet.datasets.processor.point_feature_encoder import PointFeatureEncoder

from .road_modulation_features_p3b import (
    DEFAULT_GROUND_MARKER, append_ground_markers, load_patchwork_ground,
    patchwork_road_features, split_ground_markers)


class P3BPointFeatureEncoder(PointFeatureEncoder):
    """Emit 12 channels while advertising the unchanged B0 width of eight."""

    def __init__(self, config, road_config, point_cloud_range=None, rot_num=1):
        super().__init__(config, point_cloud_range=point_cloud_range,
                         rot_num=rot_num)
        self.road_config = road_config
        self.marker = float(road_config.get(
            'GROUND_MARKER', DEFAULT_GROUND_MARKER))

    @property
    def num_point_features(self):
        # Model construction must remain exactly compatible with the B0 checkpoint.
        return int(self.road_config.get('BASE_FEATURE_DIM', 8))

    def forward(self, data_dict):
        cfg = self.road_config
        for index in range(self.rot_num):
            suffix = '' if index == 0 else str(index)
            lidar_key, virtual_key = 'points' + suffix, 'points_mm' + suffix
            lidar, ground = split_ground_markers(
                data_dict[lidar_key], marker=self.marker)
            virtual = np.asarray(data_dict[virtual_key], dtype=np.float32)
            prior, valid = patchwork_road_features(
                virtual[:, :3], ground,
                local_radius=float(cfg.get('LOCAL_RADIUS', 5.0)),
                local_min_points=int(cfg.get('LOCAL_MIN_POINTS', 6)),
                quality_count=int(cfg.get('QUALITY_COUNT', 32)),
                quality_rmse_scale=float(cfg.get('QUALITY_RMSE_SCALE', 0.15)),
                height_clip=tuple(cfg.get('HEIGHT_CLIP', [-3.0, 5.0])),
                max_tilt_degrees=float(cfg.get('MAX_TILT_DEGREES', 20.0)))
            data_dict[lidar_key] = np.concatenate((
                lidar.astype(np.float32, copy=False),
                np.zeros((len(lidar), 4), dtype=np.float32)), axis=1)
            data_dict[virtual_key] = np.concatenate((virtual, prior), axis=1)
            data_dict['road_diagnostics' + suffix] = np.asarray(
                [float(valid), float(len(ground))], dtype=np.float32)

        # The configured encoder keeps all 12 actual channels.  The property
        # above only controls B0-compatible network construction.
        for index in range(self.rot_num):
            suffix = '' if index == 0 else str(index)
            data_dict['points' + suffix] = data_dict['points' + suffix][:, :12]
            data_dict['points_mm' + suffix] = data_dict['points_mm' + suffix][:, :12]
        data_dict['use_lead_xyz'] = True
        return data_dict


class KittiDatasetRoadModulationP3B(KittiDatasetMM):
    """Carry Patchwork++ points through augmentation, then remove them."""

    def __init__(self, dataset_cfg, class_names, training=True, root_path=None,
                 logger=None):
        super().__init__(dataset_cfg, class_names, training=training,
                         root_path=root_path, logger=logger)
        road_cfg = dataset_cfg.ROAD_MODULATION_P3B
        self.ground_root = Path(str(road_cfg.GROUND_ROOT))
        self.ground_extension = str(road_cfg.get('GROUND_EXTENSION', '.bin'))
        if not self.ground_extension.startswith('.'):
            self.ground_extension = '.' + self.ground_extension
        self.ground_num_features = int(road_cfg.get('GROUND_NUM_FEATURES', 4))
        self.ground_marker = float(road_cfg.get(
            'GROUND_MARKER', DEFAULT_GROUND_MARKER))
        if not self.ground_root.is_dir():
            raise FileNotFoundError(
                'Patchwork++ ground directory not found: %s' % self.ground_root)
        if int(dataset_cfg.POINT_FEATURE_ENCODING.num_features) != 12:
            raise ValueError('P3B voxelization requires num_features=12')
        # DataProcessor was already created for 12 channels by the base class.
        self.point_feature_encoder = P3BPointFeatureEncoder(
            dataset_cfg.POINT_FEATURE_ENCODING, road_cfg,
            point_cloud_range=self.point_cloud_range, rot_num=self.rot_num)

    def get_lidar_mm(self, idx):
        points = super().get_lidar_mm(idx)
        path = self.ground_root / ('%s%s' % (idx, self.ground_extension))
        raw_lidar = self.get_lidar(idx)
        ground = load_patchwork_ground(
            path, num_features=self.ground_num_features,
            source_points=raw_lidar)
        return append_ground_markers(
            points, ground, marker=self.ground_marker)


def register_dataset():
    import pcdet.datasets as datasets
    datasets.__all__['KittiDatasetRoadModulationP3B'] = \
        KittiDatasetRoadModulationP3B
