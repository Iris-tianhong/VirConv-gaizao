"""Offline reconstruction of routed VirConv predictions and KITTI evaluation."""

import copy
import pickle

import numpy as np

from .run_v6_quick_oracle import evaluate_annotations


def load_export(path):
    with np.load(path, allow_pickle=False) as data:
        return {name: data[name] for name in data.files}


def load_original_annotations(path):
    with open(path, 'rb') as stream:
        annotations = pickle.load(stream)
    if not isinstance(annotations, list):
        raise ValueError('original annotation artifact must contain a list')
    return annotations


def frame_indices(export, frame_ids):
    positions = {str(frame): index for index, frame in enumerate(export['frame_id'])}
    missing = [str(frame) for frame in frame_ids if str(frame) not in positions]
    if missing:
        raise ValueError(f'export is missing {len(missing)} requested frames')
    return np.asarray([positions[str(frame)] for frame in frame_ids], dtype=np.int64)


def routed_boxes(export, route):
    route = np.asarray(route, dtype=bool)
    valid = np.asarray(export['valid'], dtype=bool)
    if route.shape != valid.shape or np.any(route & ~valid):
        raise ValueError('route mask must align and cannot route invalid proposals')
    boxes = np.asarray(export['boxes_f']).copy()
    boxes_pxy = np.asarray(export['boxes_pxy'])
    flat_boxes = boxes.reshape(-1, boxes.shape[-1])
    flat_pxy = boxes_pxy.reshape(-1, boxes_pxy.shape[-1])
    flat_route = route.reshape(-1)
    flat_boxes[flat_route, :2] = flat_pxy[flat_route, :2]
    if not np.allclose(
        flat_boxes[:, 2:7], export['boxes_f'].reshape(-1, 7)[:, 2:7],
        atol=0.0, rtol=0.0, equal_nan=True,
    ):
        raise ValueError('non-XY routed parameters changed')
    return boxes


def build_eval_context(cfg_file, logger):
    from pcdet.config import cfg, cfg_from_yaml_file
    from pcdet.datasets import build_dataloader

    cfg_from_yaml_file(cfg_file, cfg)
    dataset, _, _ = build_dataloader(
        dataset_cfg=cfg.DATA_CONFIG,
        class_names=cfg.CLASS_NAMES,
        batch_size=1,
        dist=False,
        workers=0,
        logger=logger,
        training=False,
    )
    post = cfg.MODEL.POST_PROCESSING
    if not post.get('WBF', True):
        raise ValueError('V6-P1 offline evaluator is frozen to VirConv WBF post-processing')
    info_position = {
        str(info['point_cloud']['lidar_idx']): index
        for index, info in enumerate(dataset.kitti_infos)
    }
    return dataset, post, info_position


def evaluate_route(dataset, post_cfg, info_position, export, selected_frame_ids, route):
    import torch

    route = np.asarray(route, dtype=bool)
    if route.shape != export['valid'].shape:
        raise ValueError('route mask must cover the complete export')
    boxes = routed_boxes(export, route)
    annotations = []
    processed_indices = []
    positions = frame_indices(export, selected_frame_ids)
    score_threshold = float(post_cfg.SCORE_THRESH)
    for export_index in positions:
        frame_id = str(export['frame_id'][export_index])
        scores = np.asarray(export['scores_f_inference'][export_index], dtype=np.float32)
        score_mask = scores > score_threshold
        box_dict = {
            'pred_boxes': torch.from_numpy(
                boxes[export_index][score_mask].astype(np.float32, copy=False)),
            'pred_scores': torch.from_numpy(scores[score_mask]),
            'pred_labels': torch.ones(int(score_mask.sum()), dtype=torch.long),
            'WBF': True,
            'IoU': float(post_cfg.get('IoU', .85)),
            'RL': bool(post_cfg.get('RL', False)),
            'SCORE_THRESH': score_threshold,
        }
        info_index = info_position[frame_id]
        info = dataset.kitti_infos[info_index]
        batch = {
            'frame_id': [frame_id],
            'calib': [dataset.get_calib(frame_id)],
            'image_shape': [info['image']['image_shape']],
        }
        annotations.extend(dataset.generate_prediction_dicts(
            batch, [box_dict], dataset.class_names, output_path=None))
        processed_indices.append(info_index)
    result_string, result_dict = evaluate_annotations(
        dataset, annotations, processed_indices)
    return result_string, result_dict, annotations


def evaluate_saved_original(dataset, info_position, annotations, selected_frame_ids):
    by_frame = {}
    for annotation in annotations:
        frame_id = str(annotation.get('frame_id'))
        if frame_id in by_frame:
            raise ValueError(f'duplicate saved original annotation for {frame_id}')
        by_frame[frame_id] = annotation
    requested = [str(frame_id) for frame_id in selected_frame_ids]
    missing = [frame_id for frame_id in requested if frame_id not in by_frame]
    if missing:
        raise ValueError(f'saved original annotations miss {len(missing)} frames')
    selected = [copy.deepcopy(by_frame[frame_id]) for frame_id in requested]
    indices = [info_position[frame_id] for frame_id in requested]
    return evaluate_annotations(dataset, selected, indices)
