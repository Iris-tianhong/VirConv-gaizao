"""KITTI real-LiDAR dataset with offline DINOv2 image feature loading and invalid-region tracking."""
import copy
import numpy as np

from pathlib import Path

from pcdet.config import cfg
from pcdet.datasets.kitti.kitti_dataset import KittiDataset
from pcdet.models.model_utils import model_nms_utils
from pcdet.utils import box_utils, common_utils
from pcdet.utils.virtual_semantic import PIXEL_STRIDE, image_projection


class KittiDatasetFusion(KittiDataset):
    def __init__(self, dataset_cfg, class_names, training=True, root_path=None, logger=None):
        if root_path is not None:
            root_path = Path(root_path)
        elif dataset_cfg is not None and 'DATA_PATH' in dataset_cfg:
            configured = Path(dataset_cfg.DATA_PATH)
            if not configured.exists():
                alt = cfg.ROOT_DIR / 'data' / 'kitti'
                if alt.exists():
                    root_path = alt
        super().__init__(
            dataset_cfg=dataset_cfg, class_names=class_names,
            training=training, root_path=root_path, logger=logger
        )
    """
    Real-point KITTI dataset aligned with OpenPCDet Voxel R-CNN baseline:
      - Reads only real LiDAR points from velodyne/*.bin (4 features: x, y, z, intensity).
      - Loads cached DINOv2 features from IMAGE_FEATURE_DIR using np.load(..., mmap_mode='r').
      - Tracks synthetic/relocated 2D regions in a standalone single-channel image_invalid_grid (stride=4).
      - Disables VirConv's <25px short-box +2px height adjustment by default.
    """

    def load_image_feature(self, idx, image_feat_dir):
        feat_root = self.dataset_cfg.get('IMAGE_FEATURE_ROOT', None)
        split_folder = 'training' if self.split != 'test' else 'testing'
        dir_path = Path(image_feat_dir)
        if feat_root:
            feat_path = Path(feat_root) / split_folder / dir_path / ('%s.npy' % idx)
        elif dir_path.is_absolute():
            if (dir_path / split_folder).is_dir():
                feat_path = dir_path / split_folder / ('%s.npy' % idx)
            else:
                feat_path = dir_path / ('%s.npy' % idx)
        else:
            feat_path = self.root_split_path / dir_path / ('%s.npy' % idx)
        if not feat_path.is_file():
            raise FileNotFoundError(f'Missing cached image feature: {feat_path}')
        feat_mmap = np.load(str(feat_path), mmap_mode='r')
        if feat_mmap.ndim != 3:
            raise ValueError(f'Expected 3D (C, Hf, Wf) image feature in {feat_path}, got {feat_mmap.shape}')
        # Copy into contiguous array so downstream multimodal GT-sampling hooks can edit per-frame features safely.
        return np.array(feat_mmap, copy=True)

    def generate_prediction_dicts(self, batch_dict, pred_dicts, class_names, output_path=None):
        short_box_adjust = self.dataset_cfg.get('SHORT_BOX_HEIGHT_ADJUST', False)

        def get_template_prediction(num_samples):
            return {
                'name': np.zeros(num_samples), 'truncated': np.zeros(num_samples),
                'occluded': np.zeros(num_samples), 'alpha': np.zeros(num_samples),
                'bbox': np.zeros([num_samples, 4]), 'dimensions': np.zeros([num_samples, 3]),
                'location': np.zeros([num_samples, 3]), 'rotation_y': np.zeros(num_samples),
                'score': np.zeros(num_samples), 'boxes_lidar': np.zeros([num_samples, 7])
            }

        def generate_single_sample_dict(batch_index, box_dict):
            pred_scores = box_dict['pred_scores'].cpu().numpy()
            pred_boxes = box_dict['pred_boxes'].cpu().numpy()
            pred_labels = box_dict['pred_labels'].cpu().numpy()

            if 'WBF' in box_dict:
                pred_labels, pred_scores, pred_boxes = model_nms_utils.compute_WBF(
                    pred_labels, pred_scores, pred_boxes,
                    iou_thresh=box_dict['IoU'],
                    retain_low=box_dict['RL'],
                    score_thresh=box_dict['SCORE_THRESH']
                )

            pred_dict = get_template_prediction(pred_scores.shape[0])
            if pred_scores.shape[0] == 0:
                return pred_dict

            calib = batch_dict['calib'][batch_index]
            image_shape = batch_dict['image_shape'][batch_index]
            pred_boxes_camera = box_utils.boxes3d_lidar_to_kitti_camera(pred_boxes, calib)
            pred_boxes_img = box_utils.boxes3d_kitti_camera_to_imageboxes(
                pred_boxes_camera, calib, image_shape=image_shape
            )

            pred_dict['name'] = np.array(class_names)[pred_labels - 1]
            pred_dict['alpha'] = -np.arctan2(-pred_boxes[:, 1], pred_boxes[:, 0]) + pred_boxes_camera[:, 6]
            pred_dict['bbox'] = pred_boxes_img
            if short_box_adjust:
                height = pred_dict['bbox'][:, 3] - pred_dict['bbox'][:, 1]
                pred_dict['bbox'][height < 25, 3] += 2
            pred_dict['dimensions'] = pred_boxes_camera[:, 3:6]
            pred_dict['location'] = pred_boxes_camera[:, 0:3]
            pred_dict['rotation_y'] = pred_boxes_camera[:, 6]
            pred_dict['score'] = pred_scores
            pred_dict['boxes_lidar'] = pred_boxes
            return pred_dict

        annos = []
        for index, box_dict in enumerate(pred_dicts):
            frame_id = batch_dict['frame_id'][index]
            single_pred_dict = generate_single_sample_dict(index, box_dict)
            single_pred_dict['frame_id'] = frame_id
            annos.append(single_pred_dict)

            if output_path is not None:
                cur_det_file = output_path / ('%s.txt' % frame_id)
                with open(cur_det_file, 'w') as f:
                    bbox = single_pred_dict['bbox']
                    loc = single_pred_dict['location']
                    dims = single_pred_dict['dimensions']  # lhw -> hwl
                    for idx in range(len(bbox)):
                        print('%s -1 -1 %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f'
                              % (single_pred_dict['name'][idx], single_pred_dict['alpha'][idx],
                                 bbox[idx][0], bbox[idx][1], bbox[idx][2], bbox[idx][3],
                                 dims[idx][1], dims[idx][2], dims[idx][0], loc[idx][0],
                                 loc[idx][1], loc[idx][2], single_pred_dict['rotation_y'][idx],
                                 single_pred_dict['score'][idx]), file=f)
        return annos

    def __getitem__(self, index):
        if self._merge_all_iters_to_one_epoch:
            index = index % len(self.kitti_infos)

        info = copy.deepcopy(self.kitti_infos[index])
        sample_idx = info['point_cloud']['lidar_idx']

        points = self.get_lidar(sample_idx)
        calib = self.get_calib(sample_idx)
        img_shape = np.asarray(info['image']['image_shape'], dtype=np.int32)

        if self.dataset_cfg.FOV_POINTS_ONLY:
            pts_rect = calib.lidar_to_rect(points[:, 0:3])
            fov_flag = self.get_fov_flag(pts_rect, img_shape, calib)
            points = points[fov_flag]

        grid_shape = tuple((img_shape + PIXEL_STRIDE - 1) // PIXEL_STRIDE)
        input_dict = {
            'points': points,
            'frame_id': sample_idx,
            'calib': calib,
            'ori_image_shape': img_shape.astype(np.float32),
            'calib_P': image_projection(calib),
            'fusion_aug_param': np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32),
            'fusion_aug_translation': np.zeros(3, dtype=np.float32),
            'image_invalid_grid': np.zeros(grid_shape, dtype=np.float32),
        }

        image_feat_dir = self.dataset_cfg.get('IMAGE_FEATURE_DIR', None)
        if image_feat_dir:
            input_dict['image_feat'] = self.load_image_feature(sample_idx, image_feat_dir)

        if 'annos' in info:
            annos = info['annos']
            annos = common_utils.drop_info_with_name(annos, name='DontCare')
            loc, dims, rots = annos['location'], annos['dimensions'], annos['rotation_y']
            gt_names = annos['name']
            gt_boxes_camera = np.concatenate([loc, dims, rots[..., np.newaxis]], axis=1).astype(np.float32)
            gt_boxes_lidar = box_utils.boxes3d_kitti_camera_to_lidar(gt_boxes_camera, calib)

            input_dict.update({
                'gt_names': gt_names,
                'gt_boxes': gt_boxes_lidar,
            })
            road_plane = self.get_road_plane(sample_idx)
            if road_plane is not None:
                input_dict['road_plane'] = road_plane

        data_dict = self.prepare_data(data_dict=input_dict)
        data_dict['image_shape'] = img_shape
        data_dict['calib'] = calib
        return data_dict
