"""Read-only G1/B1 checkpoint diagnostics. Run as python -m tools.experiments.g2.diagnose."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np

from .diagnostic_metrics import (BINS, detection_rows, detection_summary, distribution,
                                gradient_stats, ground_summary, paired_detection,
                                write_csv, write_json)


def array_hash(arrays):
    digest = hashlib.sha256()
    for name, value in sorted(arrays.items()):
        if isinstance(value, np.ndarray) and value.dtype.kind not in 'OUS':
            digest.update(name.encode())
            digest.update(str((value.dtype, value.shape)).encode())
            digest.update(memoryview(np.ascontiguousarray(value).reshape(-1)).cast('B'))
    return digest.hexdigest()


def batch_input_hash(batch):
    arrays = dict(batch)
    for index, calib in enumerate(batch.get('calib', ())):
        for field in ('P2', 'R0', 'V2C'):
            arrays['calib/{}/{}'.format(index, field)] = getattr(calib, field)
    return array_hash(arrays)


def validate_comparison(configs, comparison, tasks):
    if configs[0].DATA_CONFIG != configs[1].DATA_CONFIG:
        raise ValueError('Paired data configurations differ')
    left, right = (copy.deepcopy(cfg.MODEL) for cfg in configs)
    if comparison in ('b1_detach', 'semclean_detach'):
        if set(tasks) != {'detection'}:
            raise ValueError('Detach comparisons support detection only')
        pooling = 'mean_z_stats' if comparison == 'b1_detach' else 'mean'
        if any(model.get('GROUND_POOLING', 'mean') != pooling for model in (left, right)):
            raise ValueError('Detach comparison requires {} on both sides'.format(pooling))
        if left.pop('GROUND_DETACH_FEATURES', False) is not False or right.pop('GROUND_DETACH_FEATURES', False) is not True:
            raise ValueError('--runs order must be attached then detached')
        if pooling == 'mean':
            for model in (left, right):
                model.pop('GROUND_POOLING', None)
        names = ('b1' if pooling == 'mean_z_stats' else 'semclean', 'detach')
    else:
        if left.get('GROUND_POOLING', 'mean') != 'mean' or right.get('GROUND_POOLING') != 'mean_z_stats':
            raise ValueError('--runs order must be G1-SemClean then G2-B1')
        if left.get('GROUND_DETACH_FEATURES', False) or right.get('GROUND_DETACH_FEATURES', False):
            raise ValueError('Use --comparison b1_detach for detached checkpoints')
        left.pop('GROUND_POOLING', None)
        right.pop('GROUND_POOLING', None)
        names = ('semclean', 'b1')
    if left != right:
        raise ValueError('Paired model configurations differ beyond the selected comparison')
    return names


def load_config(run, args, identity=False):
    from easydict import EasyDict
    from pcdet.config import cfg_from_yaml_file
    from tools.train_kitti_mini2 import attach_subset
    cfg = cfg_from_yaml_file(str(run/'effective_config.yaml'), EasyDict())
    attach_subset(cfg, args.data_root, args.subset_dir)
    if cfg.MODEL.BACKBONE_3D.NAME != 'VirConv8x' or cfg.CLASS_NAMES != ['Car']:
        raise ValueError('This diagnostic expects the current VirConv8x / Car protocol')
    if identity:
        cfg.DATA_CONFIG.ROT_NUM = 1
        for aug in cfg.DATA_CONFIG.X_TRANS.AUG_CONFIG_LIST:
            field, value = {'world_rotation': ('WORLD_ROT_ANGLE', [0.]),
                            'world_flip': ('ALONG_AXIS_LIST', [0.]),
                            'world_scaling': ('WORLD_SCALE_RANGE', [1.])}[aug.NAME]
            aug[field] = value
    return cfg


def dataset_for(cfg, logger):
    from pcdet.datasets import build_dataloader
    dataset, _, _ = build_dataloader(cfg.DATA_CONFIG, cfg.CLASS_NAMES, 1, dist=False,
                                     workers=0, logger=logger, training=False)
    return dataset


def batches(dataset, indices, batch_size, seed):
    from pcdet.utils.common_utils import set_random_seed
    for offset in range(0, len(indices), batch_size):
        selected = indices[offset:offset+batch_size]
        samples = []
        for index in selected:
            # Model forward and sampling must not perturb the next frame's input RNG.
            set_random_seed(seed+int(index))
            samples.append(dataset[int(index)])
        yield selected, dataset.collate_batch(samples)


def ablate_input(value, variant, feature_channels):
    """Only head input changes. Empty cells and sparse support remain untouched."""
    result = value.clone()
    if variant == 'no_z':
        result[:, feature_channels:] = 0
    elif variant == 'no_features':
        result[:, :feature_channels] = 0
    elif variant == 'z_mean_only':
        result[:, :feature_channels] = 0
        result[:, feature_channels+1:] = 0
    else:
        raise ValueError(variant)
    return result


def collect_ground(parts, variant, audit, scale):
    labels = audit['labels']
    error = (audit['prediction']-labels[:, 3])/scale[labels[:, 0].astype(int)]
    for lo, hi in BINS:
        keep = audit['reachable'] & (labels[:, 4] >= lo) & (labels[:, 4] < hi)
        parts.setdefault((variant, lo), []).append(error[keep])


def raw_gt(dataset, index):
    from pcdet.utils.box_utils import boxes3d_kitti_camera_to_lidar
    info = dataset.kitti_infos[index]
    ann = info['annos']
    keep = ann['name'] == 'Car'
    camera = np.column_stack((ann['location'][keep], ann['dimensions'][keep], ann['rotation_y'][keep]))
    boxes = boxes3d_kitti_camera_to_lidar(camera, dataset.get_calib(info['point_cloud']['lidar_idx']))
    return boxes.astype(np.float32), np.asarray(ann['difficulty'])[keep]


def evaluate(model, dataset, cfg, args, out, logger):
    import torch
    from pcdet.models import load_data_to_gpu
    from pcdet.ops.iou3d_nms import iou3d_nms_utils as iou_utils
    model.eval()
    head = model.ground_head
    head.export_samples = True
    parts, records, signatures = {}, [], []
    indices = list(range(len(dataset)))
    if args.eval_frames:
        indices = indices[:args.eval_frames]
    if 'detection' in args.tasks:
        (out/'detections').mkdir()
    fingerprint = batch_input_hash if getattr(args, 'comparison', None) == 'semclean_detach' else array_hash
    with torch.no_grad():
        for selected, batch in batches(dataset, indices, args.batch_size, args.seed):
            signatures.append(dict(frames=list(map(str, batch['frame_id'])), input_hash=fingerprint(batch)))
            load_data_to_gpu(batch)
            predictions, _, result = model(batch)
            original = {k: v.copy() for k, v in head.audit_samples.items()}
            signatures[-1]['ground_population_hash'] = array_hash(
                {k: original[k] for k in ('labels', 'reachable', 'same')})
            scales = batch['transform_param'][:, 0, 2].cpu().numpy()
            if 'inputs' in args.tasks:
                collect_ground(parts, 'full', original, scales)
                if head.pooling == 'mean_z_stats':
                    sparse = result['multi_scale_3d_features_mm']['x_conv3']
                    for variant in ('no_z', 'no_features', 'z_mean_only'):
                        hook = head.predict.register_forward_pre_hook(
                            lambda module, values, name=variant: (ablate_input(values[0], name, sparse.features.shape[1]),))
                        try:
                            head(sparse, batch['ground_points'], batch['batch_size'], batch['transform_param'][:, 0, 2])
                        finally:
                            hook.remove()
                        audit = head.audit_samples
                        for name in ('labels', 'reachable', 'same'):
                            if not np.array_equal(original[name], audit[name]):
                                raise RuntimeError('Ablation changed ground population: '+name)
                        collect_ground(parts, variant, audit, scales)
            if 'detection' in args.tasks:
                # This route includes the project's WBF, performed in the dataset exporter.
                annos = dataset.generate_prediction_dicts(batch, predictions, cfg.CLASS_NAMES)
                for index, ann in zip(selected, annos):
                    frame = str(ann['frame_id'])
                    keep = (ann['name'] == 'Car') & (ann['score'] >= args.score_threshold)
                    pred = np.asarray(ann['boxes_lidar'][keep], dtype=np.float32)
                    scores = ann['score'][keep]
                    gt, difficulty = raw_gt(dataset, int(index))
                    iou3d = np.zeros((len(pred), len(gt)), dtype=np.float32)
                    bev = iou3d.copy()
                    if len(pred) and len(gt):
                        p, g = torch.from_numpy(pred).cuda(), torch.from_numpy(gt).cuda()
                        iou3d = iou_utils.boxes_iou3d_gpu(p, g).cpu().numpy()
                        bev = iou_utils.boxes_iou_bev(p, g).cpu().numpy()
                    records.extend(detection_rows(frame, gt, difficulty, pred, scores, iou3d, bev,
                                                   cfg.DATA_CONFIG.POINT_CLOUD_RANGE))
                    np.savez_compressed(str(out/'detections'/(frame+'.npz')), gt=gt, difficulty=difficulty,
                                        predictions=pred, scores=scores, iou3d=iou3d, iou_bev=bev)
            logger.info('Evaluation %d/%d frames', min(len(indices), selected[-1]+1), len(indices))
            del predictions, result, batch
    write_json(out/'eval_inputs.json', signatures)
    if parts:
        write_csv(out/'input_dependence.csv', ground_summary(parts))
    if 'detection' in args.tasks:
        write_csv(out/'detection_gt.csv', records)
        write_csv(out/'detection_summary.csv', detection_summary(records))
    return records, signatures


def choose_gradient_indices(dataset, cfg, args):
    n = args.gradient_batches*args.gradient_batch_size
    if n > len(dataset):
        raise ValueError('Gradient frame budget exceeds validation size')
    far = []
    root = args.data_root/cfg.DATA_CONFIG.GROUND_LABEL_DIR
    for index, info in enumerate(dataset.kitti_infos):
        labels = np.load(str(root/(info['point_cloud']['lidar_idx']+'.npy')), allow_pickle=False)
        if np.any((labels[:, 0] >= 50) & (labels[:, 0] < 70.4)):
            far.append(index)
    rng = np.random.RandomState(args.seed)
    selected = list(rng.permutation(far)[:n//2])
    remaining = np.array(sorted(set(range(len(dataset)))-set(selected)))
    selected.extend(rng.permutation(remaining)[:n-len(selected)].tolist())
    # Mix far-labelled and uniform selections into batches; save exact order.
    rng.shuffle(selected)
    return [int(index) for index in selected]


def gradients(model, dataset, cfg, args, out, logger, indices):
    import torch
    from pcdet.models import load_data_to_gpu
    from pcdet.utils.common_utils import set_random_seed
    model.train()
    for module in model.modules():
        if isinstance(module, (torch.nn.modules.batchnorm._BatchNorm, torch.nn.modules.dropout._DropoutNd)):
            module.eval()
    model.backbone_3d.layer_discard_rate = 0.
    model.roi_head.rot_num = 1
    model.ground_head.eval()
    model.ground_head.export_samples = True
    buffers = {name: value.detach().clone() for name, value in model.named_buffers()}
    groups = {'head': list(model.ground_head.parameters()), 'real': []}
    for name, param in model.backbone_3d.named_parameters():
        group = name.split('.')[0]
        if group in ('vir_conv1', 'vir_conv2', 'vir_conv3'):
            groups.setdefault(group, []).append(param)
        elif not group.startswith('vir_'):
            groups['real'].append(param)
    if set(groups) != {'head', 'real', 'vir_conv1', 'vir_conv2', 'vir_conv3'}:
        raise RuntimeError('Unexpected backbone groups')
    rows, signatures = [], []
    weight = float(cfg.MODEL.GROUND_WEIGHT)
    for batch_index, (selected, batch) in enumerate(batches(dataset, indices, args.gradient_batch_size, args.seed)):
        signatures.append(dict(frames=list(map(str, batch['frame_id'])), input_hash=array_hash(batch)))
        load_data_to_gpu(batch)
        if not torch.allclose(batch['transform_param'][:, 0], batch['transform_param'].new_tensor([0., 0., 1.])):
            raise RuntimeError('Gradient GT and inputs require identity transform')
        batch['aug_param'] = batch.pop('transform_param')[:, 0]
        set_random_seed(args.seed+batch_index)
        model.dense_head.forward_ret_dict.clear()
        model.roi_head.forward_ret_dict.clear()
        for module in model.module_list:
            batch = module(batch)
        sparse = batch['multi_scale_3d_features_mm']['x_conv3']
        ground, metrics, _, _ = model.ground_head(sparse, batch['ground_points'], batch['batch_size'], batch['aug_param'][:, 2])
        signatures[-1]['ground_population_hash'] = array_hash(
            {k: model.ground_head.audit_samples[k] for k in ('labels', 'reachable', 'same')})
        detection, _, _ = model.get_training_loss()
        if not torch.isfinite(ground) or not torch.isfinite(detection):
            raise RuntimeError('Non-finite diagnostic loss')
        current = dict(groups, newx_conv3=[sparse.features])
        targets = [p for params in current.values() for p in params]
        gg = torch.autograd.grad(ground, targets, retain_graph=True, allow_unused=True)
        dd = torch.autograd.grad(detection, targets, allow_unused=True)
        offset = 0
        for group, params in current.items():
            g, d = gg[offset:offset+len(params)], dd[offset:offset+len(params)]
            offset += len(params)
            stats = gradient_stats(g, d, weight)
            if group == 'real' and stats['ground_connected']:
                raise RuntimeError('Ground loss connected to real backbone')
            row = dict(batch=batch_index, frames=' '.join(map(str, batch['frame_id'])), group=group,
                       ground_loss=float(ground.item()), detection_loss=float(detection.item()), **stats)
            row.update(metrics)
            rows.append(row)
        # A connected zero gradient is valid at convergence; disconnection is not.
        if sum(v for k, v in metrics.items() if k.endswith('_reachable')):
            for row in rows[-len(current):]:
                if row['group'] != 'real' and not row['ground_connected']:
                    raise RuntimeError('Ground graph disconnected: '+row['group'])
        logger.info('Gradient batch %d/%d', batch_index+1, args.gradient_batches)
        del batch, sparse, current, targets, gg, dd, g, d, ground, detection
    for name, value in model.named_buffers():
        if not torch.equal(value, buffers[name]):
            raise RuntimeError('Diagnostic mutated model buffer: '+name)
    write_json(out/'gradient_inputs.json', signatures)
    write_csv(out/'gradient_batches.csv', rows)
    summary = []
    for group in sorted(groups.keys() | {'newx_conv3'}):
        selected = [r for r in rows if r['group'] == group]
        for metric in ('ground_norm', 'weighted_ground_norm', 'detection_norm', 'raw_ratio', 'weighted_ratio', 'cosine'):
            values = [r[metric] for r in selected if r[metric] is not None]
            summary.append(dict(group=group, metric=metric, **distribution(values),
                                negative_fraction=sum(v < 0 for v in values)/len(values)
                                if metric == 'cosine' and values else None))
    write_csv(out/'gradient_summary.csv', summary)
    return signatures


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', nargs=2, type=Path, required=True, metavar=('RUN_A', 'RUN_B'))
    parser.add_argument('--comparison', choices=('semclean_b1', 'b1_detach', 'semclean_detach'), default='semclean_b1')
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--subset-dir', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--checkpoint', choices=('last', 'best'), default='last')
    parser.add_argument('--tasks', nargs='+', choices=('inputs', 'gradients', 'detection'))
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--gradient-batch-size', type=int, default=1)
    parser.add_argument('--gradient-batches', type=int, default=64)
    parser.add_argument('--seed', type=int, default=666)
    parser.add_argument('--score-threshold', type=float, default=.4)
    parser.add_argument('--eval-frames', type=int, default=0, help='Smoke test only; 0 evaluates all validation frames')
    args = parser.parse_args(argv)
    if args.tasks is None:
        args.tasks = ['inputs', 'gradients', 'detection'] if args.comparison == 'semclean_b1' else ['detection']
    if args.out.exists() or len(set(p.resolve() for p in args.runs)) != 2:
        parser.error('Use two distinct runs and a NEW output directory')
    if min(args.batch_size, args.gradient_batch_size, args.gradient_batches) < 1 or args.eval_frames < 0:
        parser.error('Invalid frame/batch budget')
    if not 0 <= args.score_threshold <= 1:
        parser.error('Score threshold must be in [0,1]')
    import torch
    from pcdet.models import build_network
    from pcdet.utils import common_utils
    configs = [load_config(run, args) for run in args.runs]
    try:
        names = validate_comparison(configs, args.comparison, args.tasks)
    except ValueError as error:
        parser.error(str(error))
    for cfg in configs:
        if args.score_threshold < cfg.MODEL.POST_PROCESSING.SCORE_THRESH:
            parser.error('Threshold below model postprocessing would lose discarded predictions')
    args.out.mkdir(parents=True)
    protocol = dict(status='running', runs=list(map(str, args.runs)), checkpoint=args.checkpoint,
                    comparison=args.comparison, output_names=list(names),
                    seed=args.seed, tasks=args.tasks, partial=bool(args.eval_frames), score_threshold=args.score_threshold,
                    evaluation='original validation TTA + dataset WBF; deterministic per-frame input seeds',
                    ablation='zero selected channels only; fixed labels, sparse support and reachable mask; distribution shift',
                    gradient_mode='validation inputs, identity transform, train loss branches; frozen BN/Dropout; no layer discard; no optimizer',
                    gradient_batches=args.gradient_batches, gradient_batch_size=args.gradient_batch_size,
                    gradient_selection='half budget sampled from far-labelled frames, remainder uniformly from unselected validation frames; mixed order; not population representative',
                    evaluation_batch_size=args.batch_size, data_root=str(args.data_root),
                    subset_dir=str(args.subset_dir), xy_bounds=configs[0].DATA_CONFIG.POINT_CLOUD_RANGE,
                    matching='score-descending one-to-one best remaining Car GT, IoU >= .7; 3D and BEV separately',
                    population='raw Car GT center in configured XY range; no Z exclusion; moderate eligible = difficulty 0/1',
                    distance='original LiDAR GT center X: [0,30), [30,50), [50,70.4); custom recall, not official KITTI AP')
    write_json(args.out/'protocol.json', protocol)
    logger = common_utils.create_logger(str(args.out/'diagnose.log'))
    all_records, eval_signatures, grad_signatures, selected_indices, epochs = [], [], [], None, []
    for number, (run, cfg) in enumerate(zip(args.runs, configs)):
        out = args.out/names[number]
        out.mkdir()
        common_utils.set_random_seed(args.seed)
        dataset = dataset_for(cfg, logger)
        # Network constructors mutate nested model configs, so pass a deep copy.
        model = build_network(copy.deepcopy(cfg.MODEL), len(cfg.CLASS_NAMES), dataset)
        checkpoint = torch.load(str(run/(args.checkpoint+'.pth')), map_location='cpu')
        model._load_state_dict(checkpoint['model_state'], strict=True)
        epochs.append(int(checkpoint['epoch']))
        del checkpoint
        model.cuda()
        if 'inputs' in args.tasks or 'detection' in args.tasks:
            records, signatures = evaluate(model, dataset, cfg, args, out, logger)
            all_records.append(records)
            eval_signatures.append(signatures)
        if 'gradients' in args.tasks:
            grad_cfg = load_config(run, args, identity=True)
            grad_dataset = dataset_for(grad_cfg, logger)
            chosen = choose_gradient_indices(grad_dataset, grad_cfg, args)
            if selected_indices is not None and chosen != selected_indices:
                raise RuntimeError('Paired gradient frame selection differs')
            selected_indices = chosen
            grad_signatures.append(gradients(model, grad_dataset, grad_cfg, args, out, logger, chosen))
            del grad_dataset
        del model, dataset
        torch.cuda.empty_cache()
    if len(set(epochs)) != 1:
        raise RuntimeError('Paired checkpoint epochs differ')
    for signatures in (eval_signatures, grad_signatures):
        if signatures and signatures[0] != signatures[1]:
            raise RuntimeError('Paired input hashes differ')
    if 'detection' in args.tasks:
        write_csv(args.out/'paired_detection.csv', paired_detection(*all_records))
    protocol.update(status='complete', checkpoint_epochs=epochs, gradient_indices=selected_indices)
    write_json(args.out/'protocol.json', protocol)
    logger.info('Diagnostics complete: %s', args.out)


if __name__ == '__main__':
    main()
