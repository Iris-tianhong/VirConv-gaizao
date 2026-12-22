"""Runtime-registered KITTI dataset for P3A; original pcdet files stay untouched."""

import numpy as np

from pcdet.datasets.kitti.kitti_dataset_mm import KittiDatasetMM
from pcdet.datasets.processor.point_feature_encoder import PointFeatureEncoder

from .road_relative_features_p3a import append_road_features


class RoadRelativePointFeatureEncoder(PointFeatureEncoder):
    def __init__(self, config, road_config, point_cloud_range=None, rot_num=1):
        super().__init__(config, point_cloud_range=point_cloud_range, rot_num=rot_num)
        self.road_config = road_config

    def _options(self):
        cfg = self.road_config
        return {
            'rng_seed': int(cfg.get('RNG_SEED', 20260927)),
            'iterations': int(cfg.get('RANSAC_ITERATIONS', 64)),
            'inlier_threshold': float(cfg.get('INLIER_THRESHOLD', 0.15)),
            'max_fit_points': int(cfg.get('MAX_FIT_POINTS', 4000)),
            'forward_range': tuple(cfg.get('FORWARD_RANGE', [0.0, 70.4])),
            'lateral_limit': float(cfg.get('LATERAL_LIMIT', 40.0)),
            'z_range': tuple(cfg.get('Z_RANGE', [-3.2, -0.6])),
            'local_radius': float(cfg.get('LOCAL_RADIUS', 5.0)),
            'local_min_points': int(cfg.get('LOCAL_MIN_POINTS', 6)),
            'quality_count': int(cfg.get('QUALITY_COUNT', 32)),
            'quality_rmse_scale': float(cfg.get('QUALITY_RMSE_SCALE', 0.15)),
            'height_clip': tuple(cfg.get('HEIGHT_CLIP', [-3.0, 5.0])),
            'max_tilt_degrees': float(cfg.get('MAX_TILT_DEGREES', 20.0)),
        }

    def forward(self, data_dict):
        mode = str(self.road_config.MODE)
        for index in range(self.rot_num):
            suffix = '' if index == 0 else str(index)
            lidar_key, virtual_key = 'points' + suffix, 'points_mm' + suffix
            if lidar_key not in data_dict or virtual_key not in data_dict:
                raise KeyError('P3A requires late-fusion LiDAR and virtual point streams')
            lidar, virtual, diagnostics = append_road_features(
                data_dict[lidar_key], data_dict[virtual_key], mode=mode,
                **self._options())
            data_dict[lidar_key] = lidar
            data_dict[virtual_key] = virtual
            data_dict['road_diagnostics' + suffix] = np.asarray(
                [float(diagnostics['road_model_valid']), diagnostics['ground_count']],
                dtype=np.float32)
        return super().forward(data_dict)


class KittiDatasetRoadRelativeP3A(KittiDatasetMM):
    """KittiDatasetMM with road channels inserted after augmentation/splitting."""

    def __init__(self, dataset_cfg, class_names, training=True, root_path=None,
                 logger=None):
        super().__init__(dataset_cfg, class_names, training=training,
                         root_path=root_path, logger=logger)
        if not dataset_cfg.get('LATER_FUSION', True):
            raise ValueError('P3A supports only the VirConv late-fusion path')
        if self.point_feature_encoder.num_point_features != 13:
            raise ValueError('P3A POINT_FEATURE_ENCODING.num_features must be 13')
        self.point_feature_encoder = RoadRelativePointFeatureEncoder(
            dataset_cfg.POINT_FEATURE_ENCODING,
            dataset_cfg.ROAD_RELATIVE_P3A,
            point_cloud_range=self.point_cloud_range,
            rot_num=self.rot_num,
        )


def register_dataset():
    """Register only in the current process, leaving pcdet/datasets unchanged."""
    import pcdet.datasets as datasets
    datasets.__all__['KittiDatasetRoadRelativeP3A'] = KittiDatasetRoadRelativeP3A
