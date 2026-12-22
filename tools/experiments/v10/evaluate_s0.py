"""Native overall KITTI AP and explicitly defined distance-conditioned diagnostics."""

import copy
from types import FunctionType
from pathlib import Path

import numpy as np

from .run_s0_train_capacity import describe
from .export_g1a import digest

RANGES = [('0_20', 0., 20.), ('20_40', 20., 40.), ('40_60', 40., 60.),
          ('60plus', 60., np.inf), ('40plus', 40., np.inf)]


def range_cleaner(native, lower, upper):
    def clean(gt, dt, current_class, difficulty):
        _, ignored_gt, ignored_dt, dc = native(gt, dt, current_class, difficulty)
        ignored_gt, ignored_dt = np.asarray(ignored_gt), np.asarray(ignored_dt)
        for anno, ignored in ((gt, ignored_gt), (dt, ignored_dt)):
            distance = anno['s0_lidar_range']
            outside = (distance < lower) | (distance >= upper)
            ignored[outside & (ignored >= 0)] = 1
        return int(np.count_nonzero(ignored_gt == 0)), ignored_gt.tolist(), ignored_dt.tolist(), dc
    return clean


def range_evaluator(module, lower, upper):
    # Private globals keep numba kernels intact and avoid modifying the official module.
    namespace = dict(vars(module))
    for name, function in list(namespace.items()):
        if isinstance(function, FunctionType) and function.__module__ == module.__name__:
            cloned = FunctionType(function.__code__, namespace, name,
                                  function.__defaults__, function.__closure__)
            cloned.__kwdefaults__ = copy.copy(function.__kwdefaults__)
            namespace[name] = cloned
    namespace['clean_data'] = range_cleaner(module.clean_data, lower, upper)
    return namespace['get_official_eval_result']


def annotate_ranges(dataset, predictions):
    from pcdet.utils import box_utils
    gt, dt = [], copy.deepcopy(predictions)
    if len(predictions) != len(dataset.kitti_infos):
        raise ValueError('predictions do not cover the complete validation set')
    for info, prediction in zip(dataset.kitti_infos, dt):
        frame = str(info['point_cloud']['lidar_idx'])
        if str(prediction['frame_id']) != frame:
            raise ValueError('validation frame order differs')
        anno = copy.deepcopy(info['annos'])
        boxes_camera = np.column_stack([anno['location'], anno['dimensions'], anno['rotation_y']])
        boxes = box_utils.boxes3d_kitti_camera_to_lidar(boxes_camera, dataset.get_calib(frame))
        anno['s0_lidar_range'] = np.linalg.norm(boxes[:, :3], axis=1)
        prediction['s0_lidar_range'] = np.linalg.norm(prediction['boxes_lidar'][:, :3], axis=1)
        gt.append(anno)
    return gt, dt


def localization(dataset, gt, dt, official):
    errors = {name: [] for name, _, _ in RANGES}
    gt_counts = {name: 0 for name, _, _ in RANGES}
    for info, ground, detection in zip(dataset.kitti_infos, gt, dt):
        _, ignored, _, _ = official.clean_data(ground, detection, 0, 1)
        eligible = np.flatnonzero(np.asarray(ignored) == 0)  # Car Moderate GT
        for name, lower, upper in RANGES:
            gt_counts[name] += int(np.count_nonzero((ground['s0_lidar_range'][eligible] >= lower) &
                                                   (ground['s0_lidar_range'][eligible] < upper)))
        candidates = np.flatnonzero(detection['name'] == 'Car')
        if not len(eligible) or not len(candidates):
            continue
        # The native KITTI 3D overlap is in rect-camera coordinates, including bottom centers.
        def camera_boxes(anno, selected):
            return np.column_stack([anno['location'][selected], anno['dimensions'][selected], anno['rotation_y'][selected]])
        overlap = official.d3_box_overlap(camera_boxes(detection, candidates), camera_boxes(ground, eligible))
        used = set()
        for local_d in np.argsort(-detection['score'][candidates], kind='mergesort'):
            available = [g for g in range(len(eligible)) if g not in used]
            if not available:
                break
            local_g = max(available, key=lambda g: overlap[local_d, g])
            if overlap[local_d, local_g] < .7:
                continue
            used.add(local_g)
            g, d = eligible[local_g], candidates[local_d]
            value = abs(float(detection['location'][d, 2]-ground['location'][g, 2]))
            distance = ground['s0_lidar_range'][g]
            for name, lower, upper in RANGES:
                if lower <= distance < upper:
                    errors[name].append(value)
    return {name: dict(eligible_moderate_gt=gt_counts[name], matched_gt=len(values),
                      abs_camera_z_error_m=describe(values)) for name, values in errors.items()}


def metrics(dataset, predictions, detailed):
    from pcdet.datasets.kitti.kitti_object_eval_python import eval as official
    gt, dt = annotate_ranges(dataset, predictions)
    text, overall = official.get_official_eval_result(gt, dt, ['Car'])
    result = dict(overall=overall, evaluator_sha256=digest(Path(__file__)))
    if detailed:
        result['range_ap'] = {}
        for name, lower, upper in RANGES:
            report, ap = range_evaluator(official, lower, upper)(gt, dt, ['Car'])
            counts = [sum(range_cleaner(official.clean_data, lower, upper)(g, d, 0, difficulty)[0]
                          for g, d in zip(gt, dt)) for difficulty in (0, 1, 2)]
            result['range_ap'][name] = dict(ap=ap, valid_gt_easy_moderate_hard=counts)
            text += '\nDistance range '+name+' (custom diagnostic)\n'+report
        result['localization'] = localization(dataset, gt, dt, official)
        result['range_protocol'] = ('LiDAR box-center Euclidean range [lower,upper); out-of-bin GT/detections '
            'are ignored using native KITTI difficulty/DontCare rules. Custom range diagnostic, not an official KITTI leaderboard metric. '
            'Boundary-crossing predictions are assigned by predicted center range. Localization uses score-ordered one-to-one '
            '3D IoU>=0.7 matching to Moderate GT; report matched coverage with absolute camera-z error, not error alone.')
    return result, text
