"""Run frozen VirConv-T inference with virtual Fusion features scaled by alpha."""

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np

from .g0_virtual_attenuation import ALPHAS


HASH_PATHS = (
    'pcdet/models/roi_heads/ted_head.py',
    'tools/experiments/v9/g0_virtual_attenuation.py',
    'tools/experiments/v9/run_g0_virtual_attenuation.py',
)


def write_json(path, value):
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=str),
        encoding='utf-8',
    )


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def frame_id_from_batch(batch_dict):
    value = batch_dict['frame_id'][0]
    if isinstance(value, bytes):
        value = value.decode('utf-8')
    return str(value)


def valid_gt_boxes(batch_dict):
    gt = batch_dict['gt_boxes'][0]
    return gt[gt.abs().sum(dim=1) > 0, :7]


def boxes_iou3d_gpu_safe(boxes_a, boxes_b, iou_function):
    if boxes_a.ndim != 2 or boxes_b.ndim != 2:
        raise ValueError('3-D IoU inputs must be two-dimensional')
    if boxes_a.shape[1] != 7 or boxes_b.shape[1] != 7:
        raise ValueError('3-D IoU inputs must have shape Nx7 and Mx7')
    if boxes_a.shape[0] == 0 or boxes_b.shape[0] == 0:
        return boxes_a.new_zeros((boxes_a.shape[0], boxes_b.shape[0]))
    return iou_function(boxes_a, boxes_b)


def paired_iou_vectors(first_matrix, second_matrix, gt_index):
    count = len(gt_index)
    first = np.zeros(count, dtype=np.float64)
    second = np.zeros(count, dtype=np.float64)
    matched = gt_index >= 0
    if matched.any():
        rows = np.flatnonzero(matched)
        columns = gt_index[matched]
        first[matched] = first_matrix[rows, columns]
        second[matched] = second_matrix[rows, columns]
    return first, second


def capture_rng_state(torch):
    """Capture every RNG stream that can affect dataset/model inference."""
    return {
        'python': random.getstate(),
        'numpy': np.random.get_state(),
        'torch_cpu': torch.get_rng_state(),
        'torch_cuda': torch.cuda.get_rng_state_all(),
    }


def restore_rng_state(state, torch):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch_cpu'])
    torch.cuda.set_rng_state_all(state['torch_cuda'])


def scale_virtual_half(inputs, alpha):
    """Scale the MM/virtual half of ``final_feat=[cur_feat_mm, cur_feat]``."""
    if len(inputs) != 1:
        raise ValueError('Fusion first layer is expected to receive exactly one input')
    value = inputs[0]
    if value.ndim != 2 or value.shape[-1] % 2:
        raise ValueError('Fusion feature must be a 2-D tensor with an even width')
    if alpha == 1.0:
        return inputs
    scaled = value.clone()
    scaled[:, :value.shape[-1] // 2].mul_(float(alpha))
    return (scaled,)


class VirtualFeatureAttenuation(object):
    """Pre-hooks for the Fusion classification and regression first layers."""

    def __init__(self, roi_head):
        self.alpha = 1.0
        self.handles = []
        for layer in (roi_head.cls_layers[0], roi_head.reg_layers[0]):
            self.handles.append(layer.register_forward_pre_hook(self._hook))

    def _hook(self, _module, inputs):
        return scale_virtual_half(inputs, self.alpha)

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles = []

    def __enter__(self):
        return self

    def __exit__(self, _type, _value, _traceback):
        self.close()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cfg_file', default='tools/cfgs/models/kitti/VirConv-T.yaml')
    parser.add_argument(
        '--ckpt',
        default='output/cfgs/models/kitti/VirConv-T/default/ckpt/checkpoint_epoch_60.pth',
    )
    parser.add_argument('--seed', type=int, required=True, choices=(1024, 2048))
    parser.add_argument('--reference_npz', required=True)
    parser.add_argument('--geometry_npz', help='deprecated; geometry is regenerated from G0 output')
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--max_samples', type=int, default=0)
    parser.add_argument('--output_dir', required=True)
    args = parser.parse_args()
    if args.batch_size != 1 or args.workers != 0:
        raise ValueError('G0 freezes batch_size=1 and workers=0')
    if args.max_samples < 0:
        raise ValueError('--max_samples must be nonnegative')
    return args


def load_npz(path):
    with np.load(str(path), allow_pickle=False) as payload:
        return {key: payload[key] for key in payload.files}


def source_hashes(args):
    paths = [args.ckpt, args.cfg_file, args.reference_npz]
    if args.geometry_npz:
        paths.append(args.geometry_npz)
    paths.extend(HASH_PATHS)
    return {Path(path).as_posix(): sha256_file(path) for path in paths}


def validate_inputs(reference, args):
    required_reference = {
        'frame_id', 'seed', 'split_sha256',
    }
    missing = required_reference.difference(reference)
    if missing:
        raise ValueError('reference export is missing: %s' % sorted(missing))
    if int(reference['seed']) != args.seed:
        raise ValueError('reference seed does not match --seed')


def matched_iou_and_xy(boxes_by_alpha, gt_boxes, gt_index, iou_function):
    import torch

    proposal_count, alpha_count = boxes_by_alpha.shape[:2]
    candidates = torch.from_numpy(
        boxes_by_alpha.transpose(1, 0, 2).reshape(-1, 7)
    ).to(gt_boxes)
    matrix = boxes_iou3d_gpu_safe(candidates, gt_boxes, iou_function)
    matrix = matrix.detach().cpu().numpy().reshape(alpha_count, proposal_count, -1)
    iou = np.zeros((proposal_count, alpha_count), dtype=np.float64)
    xy_error = np.full((proposal_count, alpha_count), np.nan, dtype=np.float64)
    matched = gt_index >= 0
    for alpha_index in range(alpha_count):
        _, iou[:, alpha_index] = paired_iou_vectors(
            matrix[alpha_index], matrix[alpha_index], gt_index)
        if matched.any():
            rows = np.flatnonzero(matched)
            gt_np = gt_boxes.detach().cpu().numpy()
            xy_error[matched, alpha_index] = np.linalg.norm(
                boxes_by_alpha[rows, alpha_index, :2] - gt_np[gt_index[matched], :2],
                axis=1,
            )
    return iou, xy_error


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    write_json(output_dir / 'arguments.json', vars(args))
    start = time.time()
    summary = {'status': 'invalid', 'failure_reason': 'run did not complete'}

    try:
        reference = load_npz(args.reference_npz)
        validate_inputs(reference, args)
        initial_hashes = source_hashes(args)
        write_json(output_dir / 'source_hashes.json', {'before': initial_hashes})

        from pcdet.config import cfg, cfg_from_yaml_file
        from pcdet.datasets import build_dataloader
        from pcdet.models import build_network, load_data_to_gpu
        from pcdet.ops.iou3d_nms import iou3d_nms_utils
        from pcdet.utils import common_utils
        import torch

        logger = common_utils.create_logger(output_dir / 'run.log', rank=0)
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        cfg_from_yaml_file(args.cfg_file, cfg)
        dataset, dataloader, _ = build_dataloader(
            dataset_cfg=cfg.DATA_CONFIG,
            class_names=cfg.CLASS_NAMES,
            batch_size=1,
            dist=False,
            workers=0,
            logger=logger,
            training=False,
        )
        if len(dataset) != len(reference['frame_id']):
            raise ValueError('dataset/reference scene counts differ')
        if args.max_samples == 0 and len(dataset) != 3769:
            raise ValueError('full G0 requires 3769 KITTI val scenes')
        limit = len(dataset) if args.max_samples == 0 else min(args.max_samples, len(dataset))
        model = build_network(
            model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=dataset)
        model.load_params_from_file(filename=args.ckpt, logger=logger, to_cpu=False)
        model.cuda()
        model.eval()
        model.roi_head.v6q_export_enabled = True

        stores = {
            'frame_id': [], 'proposal_id': [], 'valid': [], 'matched': [],
            'gt_index': [], 'difficulty': [], 'distance': [],
            'initial_rois': [], 'proposal_scores': [],
            'boxes_by_alpha': [], 'scores_by_alpha': [],
            'iou_by_alpha': [], 'xy_error_by_alpha': [],
            'fusion_pxy_gain': [],
        }
        max_control_repeat_box_error = 0.0
        baseline_index = int(np.flatnonzero(np.isclose(ALPHAS, 1.0))[0])
        nonbaseline_indices = [
            index for index in range(len(ALPHAS)) if index != baseline_index]
        for frame_index, batch_dict in enumerate(dataloader):
            if frame_index >= limit:
                break
            load_data_to_gpu(batch_dict)
            found_roi_head = False
            with torch.no_grad():
                for current_module in model.module_list:
                    if current_module is model.roi_head:
                        found_roi_head = True
                        break
                    batch_dict = current_module(batch_dict)
            if not found_roi_head:
                raise ValueError('model.module_list does not contain model.roi_head')

            # Freeze this exact upstream feature/proposal state for all alpha values.
            rng_before_roi = capture_rng_state(torch)
            restore_rng_state(rng_before_roi, torch)
            with torch.no_grad():
                control = model.roi_head(dict(batch_dict))
            rng_after_control = capture_rng_state(torch)
            control_payload = control['v6q_payload']

            # A second no-hook ROI pass measures within-run numerical repeatability.
            restore_rng_state(rng_before_roi, torch)
            with torch.no_grad():
                repeated_control = model.roi_head(dict(batch_dict))
            repeat_error = np.max(np.abs(
                repeated_control['v6q_payload']['boxes_f'][0].detach().cpu().numpy()
                - control_payload['boxes_f'][0].detach().cpu().numpy()))
            max_control_repeat_box_error = max(
                max_control_repeat_box_error, float(repeat_error))
            if repeat_error > 2e-4:
                raise ValueError('%s: repeated no-hook ROI is unstable: %.8g' % (
                    frame_id_from_batch(control), repeat_error))

            frame_boxes = [None] * len(ALPHAS)
            frame_scores = [None] * len(ALPHAS)
            frame_boxes[baseline_index] = (
                control_payload['boxes_f'][0].detach().cpu().numpy())
            frame_scores[baseline_index] = (
                control_payload['scores_f_inference'][0]
                .detach().cpu().numpy().reshape(-1))
            with VirtualFeatureAttenuation(model.roi_head) as attenuation:
                for alpha_index in nonbaseline_indices:
                    restore_rng_state(rng_before_roi, torch)
                    attenuation.alpha = float(ALPHAS[alpha_index])
                    with torch.no_grad():
                        returned = model.roi_head(dict(batch_dict))
                    payload = returned['v6q_payload']
                    frame_boxes[alpha_index] = (
                        payload['boxes_f'][0].detach().cpu().numpy())
                    frame_scores[alpha_index] = (
                        payload['scores_f_inference'][0]
                        .detach().cpu().numpy().reshape(-1))

            # Oracle-only extra ROI passes must not perturb the next input sample.
            restore_rng_state(rng_after_control, torch)
            current_frame = frame_id_from_batch(control)
            expected_frame = str(reference['frame_id'][frame_index])
            if current_frame != expected_frame:
                raise ValueError('%d: frame order differs (%s != %s)' % (
                    frame_index, current_frame, expected_frame))
            proposal_ids = control_payload['proposal_ids'][0].detach().cpu().numpy()
            initial_rois = (
                control_payload['initial_rois'][0, :, :7].detach().cpu().numpy())
            valid = (np.isfinite(initial_rois).all(axis=1)
                     & (initial_rois[:, 3:6] > 0).all(axis=1))

            boxes = np.stack(frame_boxes, axis=1)
            scores = np.stack(frame_scores, axis=1)
            boxes_pxy = boxes[:, baseline_index].copy()
            boxes_pxy[:, :2] = (
                control_payload['boxes_p'][0, :, :2].detach().cpu().numpy())
            candidates = np.concatenate([boxes, boxes_pxy[:, None, :]], axis=1)
            gt_boxes = valid_gt_boxes(control)
            proposal_tensor = control_payload['initial_rois'][0, :, :7]
            proposal_iou = boxes_iou3d_gpu_safe(
                proposal_tensor, gt_boxes, iou3d_nms_utils.boxes_iou3d_gpu)
            proposal_iou_np = proposal_iou.detach().cpu().numpy()
            if proposal_iou_np.shape[1]:
                best_gt = np.argmax(proposal_iou_np, axis=1)
                best_iou = proposal_iou_np[np.arange(len(proposal_ids)), best_gt]
                matched = valid & (best_iou >= 0.6)
                gt_index = np.where(matched, best_gt, -1).astype(np.int64)
            else:
                matched = np.zeros(len(proposal_ids), dtype=bool)
                gt_index = np.full(len(proposal_ids), -1, dtype=np.int64)
            all_iou, all_xy_error = matched_iou_and_xy(
                candidates, gt_boxes, gt_index, iou3d_nms_utils.boxes_iou3d_gpu)
            iou = all_iou[:, :len(ALPHAS)]
            xy_error = all_xy_error[:, :len(ALPHAS)]
            iou_pxy = all_iou[:, len(ALPHAS)]
            gain = np.full(len(gt_index), np.nan, dtype=np.float64)
            gain[matched] = iou_pxy[matched] - iou[matched, baseline_index]
            gt_np = gt_boxes.detach().cpu().numpy()
            proposal_distance = np.full(len(gt_index), np.nan, dtype=np.float64)
            if matched.any():
                proposal_distance[matched] = np.linalg.norm(
                    gt_np[gt_index[matched], :2], axis=1)
            stores['frame_id'].append(current_frame)
            stores['proposal_id'].append(proposal_ids)
            stores['valid'].append(valid)
            stores['matched'].append(matched)
            stores['gt_index'].append(gt_index)
            stores['difficulty'].append(np.full(len(gt_index), -1, dtype=np.int64))
            stores['distance'].append(proposal_distance)
            stores['initial_rois'].append(initial_rois)
            stores['proposal_scores'].append(
                control_payload['initial_proposal_scores'][0]
                .detach().cpu().numpy().reshape(-1))
            stores['boxes_by_alpha'].append(boxes)
            stores['scores_by_alpha'].append(scores)
            stores['iou_by_alpha'].append(iou)
            stores['xy_error_by_alpha'].append(xy_error)
            stores['fusion_pxy_gain'].append(gain)
            logger.info(
                'G0 seed=%d %d/%d frame=%s repeat_err=%.3g matched=%d',
                args.seed, frame_index + 1, limit, current_frame,
                repeat_error, int(matched.sum()))

        if len(stores['boxes_by_alpha']) != limit:
            raise ValueError('processed %d scenes, expected %d' % (
                len(stores['boxes_by_alpha']), limit))
        arrays = {
            'alphas': ALPHAS,
            'seed': np.asarray(args.seed),
            'split_sha256': reference['split_sha256'],
            'fusion_harm_label_source': np.asarray('current_no_hook_control_F_vs_PXY'),
        }
        arrays['frame_id'] = np.asarray(stores.pop('frame_id'))
        arrays.update({key: np.stack(value, axis=0) for key, value in stores.items()})
        np.savez_compressed(output_dir / 'g0_attenuation.npz', **arrays)

        final_hashes = source_hashes(args)
        if final_hashes != initial_hashes:
            raise ValueError('source/config/checkpoint/input hash changed during run')
        write_json(output_dir / 'source_hashes.json', {
            'before': initial_hashes, 'after': final_hashes})
        summary = {
            'status': 'complete', 'experiment': 'G0_virtual_feature_attenuation',
            'seed': args.seed, 'scene_count': limit,
            'scientific_scope': 'full_export' if args.max_samples == 0 else 'smoke_only',
            'training_performed': False, 'alpha_grid': ALPHAS.tolist(),
            'intervention': 'scale cur_feat_mm half before Fusion cls/reg first layers',
            'fusion_harm_label_source': 'current_no_hook_control_F_vs_PXY',
            'proposal_source': 'current_run_natural_dense_head_proposals',
            'geometry_status': 'must_run_v7_export_on_g0_attenuation_npz',
            'control_repeat_max_abs_box_error': max_control_repeat_box_error,
            'runtime_seconds': time.time() - start,
        }
        write_json(output_dir / 'summary.json', summary)
        logger.info('G0 export completed: %s', json.dumps(summary))
    except Exception as error:
        summary = {
            'status': 'invalid', 'seed': args.seed,
            'failure_reason': '%s: %s' % (type(error).__name__, error),
            'runtime_seconds': time.time() - start,
        }
        write_json(output_dir / 'summary.json', summary)
        raise


if __name__ == '__main__':
    main()
