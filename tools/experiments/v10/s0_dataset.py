"""Screening data path: one frozen variant, group transforms, no audit records."""

import numpy as np
from types import MethodType

from .group_trace_s0 import Registry, clean, ids, private_function, install_group_trace
from .ray_expansion_s0 import add_side_voxels, range_bin
from .run_s0_geometry_check import baseline_block

VARIANTS = {'A': None, 'B': 'fixed', 'C': 'distance_R', 'D': 'distance_r68'}


def append(data, groups, dataset, view):
    result, _, _, _ = add_side_voxels(baseline_block(data, view), groups,
        dataset.voxel_size, dataset.point_cloud_range, beta=.5,
        hard_max=24000 if dataset.training else 60000, audit=False)
    suffix = '' if view == 0 else str(view)
    for target, key in [('voxels_mm', 'voxels'), ('voxel_coords_mm', 'coords'),
                        ('voxel_num_points_mm', 'num_points')]:
        data[target+suffix] = result[key]
    return data


def install(dataset, variant, lookup, rng):
    """Instance-only hooks; A retains the original native dataset."""
    name = VARIANTS[variant]
    if name is None:
        return
    registry = Registry(lookup['models'], lookup['fixed_radius_camera_z_m'],
                        dataset.get_calib, variants=(name,), audit=False)
    if dataset.training:
        _, captures, _ = install_group_trace(dataset, registry, rng, audit=False)
        prepare = dataset.prepare_data
        def prepare_train(data_dict):
            registry.clear()
            captures.clear()
            return prepare(data_dict)
        dataset.prepare_data = prepare_train
        voxel = dataset.data_processor.data_processor_queue[-1]
        def training_voxel(data_dict):
            data = voxel(data_dict=data_dict)
            capture = captures[-1]
            groups = registry.groups(capture['points'], capture['tags'], name)
            return append(data, groups, dataset, 0)
        dataset.data_processor.data_processor_queue[-1] = training_voxel
        return

    if dataset.rot_num != 3 or dataset.x_trans is None:
        raise ValueError('S0 evaluation requires the original three X_TRANS views')
    poses = {}
    prepare = MethodType(private_function(dataset.prepare_data.__func__, registry), dataset)
    def prepare_eval(data_dict):
        registry.clear()
        poses.clear()
        data_dict['points'] = registry.register(data_dict['points'], data_dict['calib'])
        return prepare(data_dict)
    dataset.prepare_data = prepare_eval
    transform = dataset.x_trans.input_transform
    def input_transform(data_dict, trans_boxes=False):
        # Source geometry/radii are computed once, before native evaluation transforms.
        source_pose = registry.xyz[:registry.n, 0].copy()
        data = transform(data_dict, trans_boxes=trans_boxes)
        for view in range(dataset.rot_num):
            value = dataset.x_trans.forward_with_param(dict(points=source_pose.reshape(-1, 3).copy(),
                                    transform_param=data['transform_param'][view].copy()))
            poses[view] = value['points'].reshape(-1, 3, 3)
        return data
    dataset.x_trans.input_transform = input_transform
    encoder = dataset.point_feature_encoder.forward
    def encode(data_dict):
        tags = {k: ids(v) for k, v in data_dict.items()
                if k.startswith('points') and isinstance(v, np.ndarray)}
        result = encoder(clean(data_dict))
        for key, tag in tags.items():
            result[key] = np.column_stack([result[key], tag.astype(np.float32)])
        return result
    dataset.point_feature_encoder.forward = encode
    voxel = dataset.data_processor.data_processor_queue[-1]
    def evaluation_voxel(data_dict):
        groups = []
        for view in range(dataset.rot_num):
            suffix = '' if view == 0 else str(view)
            points = data_dict['points_mm'+suffix]
            tags = ids(points)
            group = np.repeat(points[:, None, :8], 3, axis=1)
            group[:, 1:, :3] = poses[view][tags, 1:]
            groups.append(dict(points=group, depth_valid=registry.valid[tags, 0],
                source_vp_id=tags, source_distance_bin=range_bin(registry.source_range[tags])))
        data = voxel(data_dict=clean(data_dict))
        for view, group in enumerate(groups):
            append(data, group, dataset, view)
        return data
    dataset.data_processor.data_processor_queue[-1] = evaluation_voxel
