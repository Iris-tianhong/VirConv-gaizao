from functools import partial

import numpy as np

from ...utils import box_utils, common_utils
from ...utils.aug_utils import invert_lidar_aug_numpy
from ...utils.virtual_semantic import exclude_image_regions
from . import augmentor_utils, database_sampler


def exclude_box_footprints(points, boxes):
    valid = np.ones(len(points), dtype=bool)
    for x, y, _, length, width, _, yaw in boxes[:, :7]:
        dx, dy = points[:, 0] - x, points[:, 1] - y
        u = dx * np.cos(yaw) + dy * np.sin(yaw)
        v = dy * np.cos(yaw) - dx * np.sin(yaw)
        valid &= (abs(u) > length / 2 + .2) | (abs(v) > width / 2 + .2)
    return points[valid]


class DataAugmentor(object):
    def __init__(self, root_path, augmentor_configs, class_names, logger=None):
        self.root_path = root_path
        self.class_names = class_names
        self.logger = logger

        self.data_augmentor_queue = []
        aug_config_list = augmentor_configs if isinstance(augmentor_configs, list) \
            else augmentor_configs.AUG_CONFIG_LIST

        for cur_cfg in aug_config_list:
            if not isinstance(augmentor_configs, list):
                if cur_cfg.NAME in augmentor_configs.DISABLE_AUG_LIST:
                    continue
            cur_augmentor = getattr(self, cur_cfg.NAME)(config=cur_cfg)
            self.data_augmentor_queue.append(cur_augmentor)

    def gt_sampling(self, config=None):
        db_sampler = database_sampler.DataBaseSampler(
            root_path=self.root_path,
            sampler_cfg=config,
            class_names=self.class_names,
            logger=self.logger,
        )
        return db_sampler

    def da_sampling(self, config=None):
        db_sampler = database_sampler.DADataBaseSampler(
            root_path=self.root_path,
            sampler_cfg=config,
            class_names=self.class_names,
            logger=self.logger,
        )
        return db_sampler

    def __getstate__(self):
        d = dict(self.__dict__)
        del d['logger']
        return d

    def __setstate__(self, d):
        self.__dict__.update(d)
   


    def random_world_rotation(self, data_dict=None, config=None):
        if data_dict is None:
            return partial(self.random_world_rotation, config=config)
        rot_range = config['WORLD_ROT_ANGLE']
        if not isinstance(rot_range, list):
            rot_range = [-rot_range, rot_range]

        gt_boxes, points, param = augmentor_utils.global_rotation(
            data_dict['gt_boxes'], data_dict['points'], rot_range=rot_range
        )

        data_dict['gt_boxes'] = gt_boxes
        data_dict['points'] = points
        if 'ground_points' in data_dict:
            g = data_dict['ground_points']
            g[:, :3] = common_utils.rotate_points_along_z(g[None, :, :3], np.array([param]))[0]
        if 'road_points' in data_dict:
            road = data_dict['road_points']
            road[:, :3] = common_utils.rotate_points_along_z(road[None, :, :3], np.array([param]))[0]
        aug_param=[param]
        data_dict['aug_param'] = aug_param
        if 'fusion_aug_param' in data_dict:
            data_dict['fusion_aug_param'][0] = float(param)
            if data_dict.get('_fusion_has_flipped', False):
                data_dict['fusion_aug_param'][3] = 1.0
            data_dict['_fusion_has_rotated'] = True

        return data_dict

    def random_world_flip(self, data_dict=None, config=None):
        if data_dict is None:
            return partial(self.random_world_flip, config=config)

        gt_boxes, points = data_dict['gt_boxes'], data_dict['points']
        for cur_axis in config['ALONG_AXIS_LIST']:
            assert cur_axis in ['x', 'y']
            gt_boxes, points, param = getattr(augmentor_utils, 'random_flip_along_%s' % cur_axis)(
                gt_boxes, points,
            )
            if param and 'ground_points' in data_dict:
                data_dict['ground_points'][:, 1 if cur_axis == 'x' else 0] *= -1
            if param and 'road_points' in data_dict:
                data_dict['road_points'][:, 1 if cur_axis == 'x' else 0] *= -1

        data_dict['gt_boxes'] = gt_boxes
        data_dict['points'] = points
        if 'aug_param' in data_dict:
            data_dict['aug_param'].append(int(param))
        else:
            data_dict['aug_param'] = [param]
        if 'fusion_aug_param' in data_dict:
            data_dict['fusion_aug_param'][1] = float(int(param))
            if not data_dict.get('_fusion_has_rotated', False):
                data_dict['fusion_aug_param'][3] = 1.0
            data_dict['_fusion_has_flipped'] = True

        return data_dict

    def random_world_scaling(self, data_dict=None, config=None):
        if data_dict is None:
            return partial(self.random_world_scaling, config=config)

        gt_boxes, points, param = augmentor_utils.global_scaling(
            data_dict['gt_boxes'], data_dict['points'], config['WORLD_SCALE_RANGE']
        )
        if 'ground_points' in data_dict:
            data_dict['ground_points'][:, :3] *= param
        if 'road_points' in data_dict:
            data_dict['road_points'][:, :3] *= param
        data_dict['gt_boxes'] = gt_boxes
        data_dict['points'] = points
        if 'aug_param' in data_dict:
            data_dict['aug_param'].append(param)
        else:
            data_dict['aug_param'] = [param]
        if 'fusion_aug_param' in data_dict:
            data_dict['fusion_aug_param'][2] = float(param)

        return data_dict


    def random_local_noise(self, data_dict=None, config=None):
        if data_dict is None:
            return partial(self.random_local_noise, config=config)
        data_dict['gt_boxes'][:, 6] = -data_dict['gt_boxes'][:, 6]
        augmentor_utils.noise_per_object_v3_(data_dict['gt_boxes'], data_dict['points'], None,
                                        data_dict.get('valid_noise', None),
                                        config['LOCAL_ROT_RANGE'], config['TRANSLATION_STD'],
                                        config['GLOBAL_ROT_RANGE'], config['EXTRA_WIDTH'])
        data_dict['gt_boxes'][:, 6] = -data_dict['gt_boxes'][:, 6]
        if 'valid_noise' in data_dict:
            data_dict.pop('valid_noise')
        return data_dict

    def random_local_trans(self, data_dict=None, config=None):
        if data_dict is None:
            return partial(self.random_local_trans, config=config)

        gt_boxes, points = data_dict['gt_boxes'], data_dict['points']

        std_x = (np.random.random()-0.5)*config.TRANSLATION_STD[0]
        std_y = (np.random.random()-0.5)*config.TRANSLATION_STD[1]
        std_z = (np.random.random()-0.5)*config.TRANSLATION_STD[2]
        param = np.array([std_x,std_y,std_z])

        data_dict['gt_boxes'][:,0:3] += param 
        if 'ground_points' in data_dict:
            data_dict['ground_points'][:, :3] += param
        if 'road_points' in data_dict:
            data_dict['road_points'][:, :3] += param
        if 'semantic_pixels' in data_dict:
            data_dict['semantic_translation'] += param
        if 'fusion_aug_translation' in data_dict:
            data_dict['fusion_aug_translation'] += param
        data_dict['points'][:,0:3] += param
        return data_dict

    def random_local_pyramid_aug(self, data_dict=None, config=None):
        """
        Refer to the paper:
            SE-SSD: Self-Ensembling Single-Stage Object Detector From Point Cloud
        """
        if data_dict is None:
            return partial(self.random_local_pyramid_aug, config=config)

        gt_boxes, points = data_dict['gt_boxes'], data_dict['points']

        gt_boxes, points, pyramids = augmentor_utils.local_pyramid_dropout(gt_boxes, points, config['DROP_PROB'])
        gt_boxes, points, pyramids = augmentor_utils.local_pyramid_sparsify(gt_boxes, points,
                                                                            config['SPARSIFY_PROB'],
                                                                            config['SPARSIFY_MAX_NUM'],
                                                                            pyramids)
        has_region_mask = ('semantic_pixels' in data_dict) or ('image_invalid_grid' in data_dict)
        swapped = [] if has_region_mask else None
        gt_boxes, points = augmentor_utils.local_pyramid_swap(gt_boxes, points,
                                                              config['SWAP_PROB'],
                                                              config['SWAP_MAX_NUM'],
                                                              pyramids, swapped)
        if swapped:
            vertices = np.concatenate(swapped).reshape(-1, 5, 3)
            if 'fusion_aug_param' in data_dict:
                vertices = invert_lidar_aug_numpy(
                    vertices,
                    aug_param=data_dict['fusion_aug_param'],
                    translation=data_dict.get('fusion_aug_translation', None),
                )
            else:
                vertices = invert_lidar_aug_numpy(
                    vertices,
                    aug_param=data_dict['aug_param'],
                    translation=data_dict['semantic_translation'],
                    flip_first=False,
                )
            exclude_image_regions(data_dict, vertices)
        data_dict['gt_boxes'] = gt_boxes
        data_dict['points'] = points
        return data_dict

    def forward(self, data_dict):
        """
        Args:
            data_dict:
                points: (N, 3 + C_in)
                gt_boxes: optional, (N, 7) [x, y, z, dx, dy, dz, heading]
                gt_names: optional, (N), string
                ...
        Returns:
        """
        for cur_augmentor in self.data_augmentor_queue:
            is_sampler = isinstance(cur_augmentor, (database_sampler.DataBaseSampler, database_sampler.DADataBaseSampler))
            is_local_noise = getattr(getattr(cur_augmentor, 'func', None), '__name__', '') == 'random_local_noise'
            has_semantics = ('semantic_pixels' in data_dict) or ('image_invalid_grid' in data_dict)
            original_boxes = (data_dict['gt_boxes'][:, :7].copy()
                              if is_local_noise and ('road_points' in data_dict or has_semantics) else None)
            data_dict = cur_augmentor(data_dict=data_dict)
            if 'ground_points' in data_dict and (is_sampler or is_local_noise):
                data_dict['ground_points'] = exclude_box_footprints(data_dict['ground_points'], data_dict['gt_boxes'])
            if 'road_points' in data_dict and is_sampler and 'valid_noise' in data_dict:
                pasted = data_dict['gt_boxes'][data_dict['valid_noise']]
                data_dict['road_points'] = exclude_box_footprints(data_dict['road_points'], pasted)
            if has_semantics and is_sampler and 'valid_noise' in data_dict:
                pasted = data_dict['gt_boxes'][data_dict['valid_noise'], :7]
                exclude_image_regions(data_dict, box_utils.boxes_to_corners_3d(pasted))
            if original_boxes is not None:
                boxes = data_dict['gt_boxes'][:, :7]
                moved = np.any(boxes != original_boxes, axis=1)
                if 'road_points' in data_dict:
                    data_dict['road_points'] = exclude_box_footprints(data_dict['road_points'], boxes[moved])
                if has_semantics:
                    affected = np.concatenate((original_boxes[moved], boxes[moved]))
                    exclude_image_regions(data_dict, box_utils.boxes_to_corners_3d(affected))

        data_dict.pop('_fusion_has_rotated', None)
        data_dict.pop('_fusion_has_flipped', None)

        data_dict['gt_boxes'][:, 6] = common_utils.limit_period(
            data_dict['gt_boxes'][:, 6], offset=0.5, period=2 * np.pi
        )
        if 'aug_param' in data_dict:
            data_dict['aug_param'] = np.array(data_dict['aug_param'])
        if 'calib' in data_dict:
            data_dict.pop('calib')
        if 'road_plane' in data_dict:
            data_dict.pop('road_plane')

        return data_dict
