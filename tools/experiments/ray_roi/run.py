"""Run a paired local-versus-ray correction on a frozen VirConv-T checkpoint."""

import argparse
import copy
import json
import pickle
from pathlib import Path
import time
from uuid import uuid4

import numpy as np

from tools.experiments.v14.g2.diagnose import batches, raw_gt
from tools.experiments.v14.g2.diagnostic_metrics import score_match
from tools.experiments.v15.ground_probe import check_anno, dataset, dump, replay, setup, sha, torch_load
from .geometry import (FAR_M, GRID_SIZE, MAX_SHIFT_M, OFFSETS_M, SUPPORT_RADIUS_M,
                       roi_queries, search_positions, unit_vector)


MODES = ('local', 'ray')
COMMON = ('lidar', 'query_info', 'supported')
CANDIDATES = ('virtual', 'relation', 'present')
METRIC = 'Car_3d/moderate_R40'


def phase(path):
    return json.loads((path / 'protocol.json').read_text(encoding='utf-8'))


def read_cache(path):
    protocol = phase(path)
    if protocol['status'] != 'complete':
        raise ValueError('The export must complete before fitting or evaluation')
    for split, frames in protocol['frames'].items():
        if {p.stem for p in (path / split).glob('*.npz')} != set(frames):
            raise ValueError('Missing or unexpected cache frames in ' + split)
    return protocol


def read_frame(cache, split, frame):
    with np.load(str(cache / split / (frame + '.npz')), allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def geometry_tokens(batch, boxes, valid, points, roi_head):
    import torch
    from .model import sample_voxels

    calib = batch['calib'][0]
    origin = calib.rect_to_lidar(np.asarray([[calib.tx, calib.ty, 0]], dtype=np.float32))[0]
    origin = origin.astype(np.float32)
    xyz, grid, distance = roi_queries(boxes, points, valid)
    with np.errstate(divide='ignore', invalid='ignore'):
        pixels, depth = calib.lidar_to_img(xyz.reshape(-1, 3))
    image_h, image_w = batch['image_shape'][0]
    in_view = ((depth > 0) & (pixels >= 0).all(axis=1) &
               (pixels < [image_w, image_h]).all(axis=1)).reshape(distance.shape)
    transform = batch.get('transform_param')
    stride = batch['multi_scale_3d_strides']['x_conv3']

    def sample(sparse, positions):
        positions = torch.from_numpy(positions).to(sparse.features.device)
        if transform is not None:
            positions = roi_head.x_trans_train.forward_with_param({
                'points': positions.reshape(-1, 3), 'transform_param': transform[0, 0],
            })['points'].reshape(positions.shape)
        features, present = sample_voxels(sparse, positions, roi_head.voxel_size,
                                         roi_head.point_cloud_range, stride)
        features = features.half().cpu().numpy()
        if not np.isfinite(features).all():
            raise ValueError('Frozen features cannot be stored as finite float16')
        return features, present.cpu().numpy()

    lidar, occupied = sample(batch['multi_scale_3d_features']['x_conv3'], xyz)
    supported = occupied & in_view & (distance <= SUPPORT_RADIUS_M) & valid[:, None]
    info = np.empty((*distance.shape, 4), dtype=np.float32)
    info[..., :3] = grid
    info[..., 3] = np.minimum(distance / SUPPORT_RADIUS_M, 1)
    result = dict(lidar=lidar, query_info=info, supported=supported, camera=origin,
                  direction=unit_vector(boxes[:, :2] - origin[:2]).astype(np.float32))
    sparse = batch['multi_scale_3d_features_mm']['x_conv3']
    for mode in MODES:
        positions, relation = search_positions(xyz, boxes, origin, mode)
        features, present = sample(sparse, positions)
        present &= supported[..., None]
        features[~present] = 0
        result.update({mode + '_virtual': features, mode + '_relation': relation, mode + '_present': present})
    return result


def box_iou(a, b, bev=False):
    import torch
    from pcdet.ops.iou3d_nms import iou3d_nms_utils

    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)), dtype=np.float32)
    operation = iou3d_nms_utils.boxes_iou_bev if bev else iou3d_nms_utils.boxes_iou3d_gpu
    a = torch.as_tensor(np.ascontiguousarray(a, dtype=np.float32), device='cuda')
    b = torch.as_tensor(np.ascontiguousarray(b, dtype=np.float32), device='cuda')
    return operation(a, b).cpu().numpy()


def export(args):
    import torch
    from pcdet.models import build_network, load_data_to_gpu
    from pcdet.utils import box_utils, common_utils

    cfg = setup(args)
    if cfg.MODEL.BACKBONE_3D.NAME != 'VirConv8x' or not cfg.DATA_CONFIG.get('LATER_FUSION', True):
        raise ValueError('Requires the separate real and virtual VirConv-T backbones')
    best = json.loads((args.baseline / 'best.json').read_text(encoding='utf-8'))
    checkpoint_path = args.baseline / best['checkpoint']
    checkpoint = torch_load(checkpoint_path)
    if int(checkpoint['epoch']) != int(best['epoch']):
        raise ValueError('Checkpoint epoch disagrees with best.json')
    args.out.mkdir(parents=True, exist_ok=False)
    logger = common_utils.create_logger(str(args.out / 'export.log'))
    datasets = {split: dataset(cfg, split, logger) for split in ('train', 'val')}
    model = build_network(copy.deepcopy(cfg.MODEL), 1, datasets['val'])
    model._load_state_dict(checkpoint['model_state'], strict=True)
    del checkpoint
    model.cuda().eval().requires_grad_(False)
    model.roi_head.v6q_export_enabled = True
    protocol = dict(status='running', cache_id=uuid4().hex, seed=args.seed,
                    checkpoint=str(checkpoint_path), checkpoint_sha256=sha(checkpoint_path),
                    partial=args.max_frames is not None, frames={}, grid_size=GRID_SIZE,
                    offsets_m=OFFSETS_M, support_radius_m=SUPPORT_RADIUS_M,
                    feature_source='x_conv3, TTA branch 0', max_correction_m=MAX_SHIFT_M)
    dump(args.out / 'protocol.json', protocol)
    with (args.out / 'config.pkl').open('wb') as stream:
        pickle.dump(cfg, stream)

    with torch.no_grad():
        for split, ds in datasets.items():
            folder = args.out / split
            folder.mkdir()
            frames, original = [], []
            indices = list(range(len(ds)))[:args.max_frames]
            for selected, batch in batches(ds, indices, 1, args.seed):
                index = selected[0]
                load_data_to_gpu(batch)
                predictions, _, result = model(batch)
                fid = str(result['frame_id'][0])
                boxes = result['batch_box_preds'][0, :, :7].cpu().numpy()
                logits = result['batch_cls_preds'][0].cpu().numpy()
                normalized = bool(result['cls_preds_normalized'])
                if not np.isfinite(boxes).all() or not np.isfinite(logits).all():
                    raise ValueError('Nonfinite frozen detector output: ' + fid)
                initial = result['v6q_payload']['initial_rois'][0, :, :7].cpu().numpy()
                valid = (initial[:, 3:6] > 0).all(axis=1) & (boxes[:, 3:6] > 0).all(axis=1)
                tokens = geometry_tokens(result, boxes, valid, ds.get_lidar(fid)[:, :3], model.roi_head)
                gt, _ = raw_gt(ds, index)
                inside = box_utils.mask_boxes_outside_range_numpy(gt, ds.point_cloud_range, min_num_corners=1)
                gt = gt[inside]
                scores = logits[:, 0] if normalized else 1 / (1 + np.exp(-np.clip(logits[:, 0], -80, 80)))
                eligible = valid & (scores > cfg.MODEL.POST_PROCESSING.SCORE_THRESH)
                values = dict(boxes=boxes, logits=logits, normalized=np.array(normalized),
                              eligible=eligible, gt=gt, **tokens)
                if split == 'train':
                    target = np.zeros(len(boxes), dtype=np.float32)
                    positive = np.zeros(len(boxes), dtype=bool)
                    indices_valid = np.flatnonzero(eligible)
                    if len(gt) and len(indices_valid):
                        bev = box_iou(boxes[indices_valid], gt, bev=True)
                        positive[indices_valid] = bev.max(axis=1) >= 0.5
                        target[indices_valid] = ((gt[bev.argmax(axis=1), :2] - boxes[indices_valid, :2]) *
                                                 tokens['direction'][indices_valid]).sum(axis=1)
                    values.update(target=target, positive=positive)
                else:
                    anno = ds.generate_prediction_dicts(result, predictions, cfg.CLASS_NAMES)[0]
                    check_anno(anno, replay(cfg, ds, index, boxes, logits, normalized))
                    original.append(anno)
                np.savez_compressed(str(folder / (fid + '.npz')), **values)
                frames.append(fid)
                if len(frames) % 100 == 0:
                    logger.info('%s %d/%d', split, len(frames), len(indices))
                del result, batch, predictions
            protocol['frames'][split] = frames
            if split == 'val':
                with (args.out / 'original.pkl').open('wb') as stream:
                    pickle.dump(original, stream)
    protocol['status'] = 'complete'
    dump(args.out / 'protocol.json', protocol)


def arguments_for(data, mode, indices, device):
    import torch

    keys = COMMON + tuple(mode + '_' + key for key in CANDIDATES)
    return [torch.as_tensor(data[key][indices], device=device) for key in keys]


def train_data(cache, frames):
    fields = COMMON + tuple(mode + '_' + key for mode in MODES for key in CANDIDATES) + ('target',)
    samples = []
    for frame in frames:
        data = read_frame(cache, 'train', frame)
        use = data['positive'] & data['supported'].any(axis=1)
        if use.any():
            samples.append({name: data[name][use] for name in fields})
    if not samples:
        raise ValueError('No matched training candidates with measured LiDAR support')
    return {name: np.concatenate([sample[name] for sample in samples]) for name in fields}


def fit(args):
    import torch
    from torch.nn.functional import smooth_l1_loss
    from .model import HEADS

    cache = read_cache(args.cache)
    data = train_data(args.cache, cache['frames']['train'])
    channels = (data['lidar'].shape[-1], data['local_virtual'].shape[-1])
    if data['ray_virtual'].shape[-1] != channels[1]:
        raise ValueError('Candidate channels differ between the two modes')
    head_type = args.head
    if head_type == 'grid' and data['lidar'].shape[1] != GRID_SIZE ** 3:
        raise ValueError('Grid head requires the existing 2x2x2 query cache')
    args.out.mkdir(parents=True, exist_ok=False)
    protocol = dict(status='running', cache_id=cache['cache_id'], seed=args.seed,
                    epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                    train_candidates=len(data['target']), device=args.device, head_type=head_type,
                    source_sha256={name: sha(Path(__file__).with_name(name)) for name in ('model.py', 'run.py')})
    dump(args.out / 'protocol.json', protocol)
    history = []
    started = time.perf_counter()
    for mode in MODES:
        if not data[mode + '_present'].any():
            raise ValueError('No occupied virtual candidate in training mode ' + mode)
        torch.manual_seed(args.seed)
        net = HEADS[head_type](*channels).to(args.device)
        with torch.no_grad():
            if net(*arguments_for(data, mode, slice(0, args.batch_size), args.device)).ne(0).any().item():
                raise ValueError('A new residual head must reproduce the frozen boxes')
        optimizer = torch.optim.Adam(net.parameters(), lr=args.lr)
        rng = np.random.RandomState(args.seed)
        for epoch in range(1, args.epochs + 1):
            epoch_started = time.perf_counter()
            loss_sum = 0.0
            order = rng.permutation(len(data['target']))
            for offset in range(0, len(order), args.batch_size):
                indices = order[offset:offset + args.batch_size]
                target = torch.as_tensor(data['target'][indices], device=args.device)
                delta = net(*arguments_for(data, mode, indices, args.device))
                loss = smooth_l1_loss(delta, target)
                if not torch.isfinite(loss).item():
                    raise ValueError('Nonfinite training loss in ' + mode)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                loss_sum += loss.item() * len(indices)
            record = dict(mode=mode, epoch=epoch, loss=loss_sum / len(order),
                          seconds=time.perf_counter() - epoch_started)
            history.append(record)
            dump(args.out / 'losses.json', history)
            print('{} {} epoch {}/{} loss {:.6f} time {:.2f}s'.format(
                head_type, mode, epoch, args.epochs, record['loss'], record['seconds']), flush=True)
        torch.save(dict(cache_id=cache['cache_id'], mode=mode, channels=channels, head_type=head_type,
                        state={k: v.detach().cpu() for k, v in net.state_dict().items()}),
                   str(args.out / (mode + '.pth')))
    protocol['seconds'] = time.perf_counter() - started
    protocol['status'] = 'complete'
    dump(args.out / 'protocol.json', protocol)


def corrected_boxes(boxes, direction, delta):
    result = boxes.copy()
    moved = delta != 0
    result[moved, :2] += direction[moved] * delta[moved, None]
    return result


def evaluate(args):
    import torch
    from pcdet.utils import common_utils
    from .model import HEADS

    cache = read_cache(args.cache)
    trained = phase(args.heads)
    if trained['status'] != 'complete' or trained['cache_id'] != cache['cache_id']:
        raise ValueError('The heads must be fitted on this complete cache')
    with (args.cache / 'config.pkl').open('rb') as stream:
        cfg = pickle.load(stream)
    with (args.cache / 'original.pkl').open('rb') as stream:
        originals = pickle.load(stream)
    modes = ('original',) + MODES
    nets, annos = {}, {mode: [] for mode in modes}
    for mode in MODES:
        saved = torch_load(args.heads / (mode + '.pth'))
        if saved['cache_id'] != cache['cache_id'] or saved['mode'] != mode:
            raise ValueError('Wrong residual checkpoint: ' + mode)
        head_type = saved.get('head_type', 'global')
        if head_type != trained.get('head_type', 'global'):
            raise ValueError('Residual architecture disagrees with training protocol')
        net = HEADS[head_type](*saved['channels']).cuda().eval()
        net.load_state_dict(saved['state'], strict=True)
        nets[mode] = net
    args.out.mkdir(parents=True, exist_ok=False)
    logger = common_utils.create_logger(str(args.out / 'evaluate.log'))
    ds = dataset(cfg, 'val', logger)
    frames = cache['frames']['val']
    if len(originals) != len(frames) or (not cache['partial'] and len(ds) != len(frames)):
        raise ValueError('Validation population differs from export')
    protocol = dict(status='running', cache_id=cache['cache_id'], frames=len(frames), partial=cache['partial'],
                    head_type=trained.get('head_type', 'global'))
    dump(args.out / 'protocol.json', protocol)
    errors = {mode: [] for mode in modes}
    hits = {mode: [] for mode in modes}
    with torch.no_grad():
        for index, frame in enumerate(frames):
            if str(ds.kitti_infos[index]['point_cloud']['lidar_idx']) != frame:
                raise ValueError('Validation frame order differs from export')
            data = read_frame(args.cache, 'val', frame)
            boxes, gt = data['boxes'], data['gt']
            camera = data['camera']
            far = np.linalg.norm(gt[:, :2], axis=1) >= FAR_M
            eligible = np.flatnonzero(data['eligible'])
            # Associate once using the original boxes and scores, then reuse the same proposal IDs.
            matched = score_match(box_iou(boxes[eligible], gt, bev=True), data['logits'][eligible, 0], 0.5)
            common = far & (matched >= 0)
            common_ids = eligible[matched[common]]
            directions = unit_vector(gt[common, :2] - camera[:2])
            for mode in modes:
                current = boxes
                if mode != 'original':
                    delta = nets[mode](*arguments_for(data, mode, slice(None), 'cuda')).cpu().numpy()
                    has_match = (data[mode + '_present'] & data['supported'][..., None]).any(axis=(1, 2))
                    if not np.isfinite(delta).all() or np.any(delta[~has_match] != 0):
                        raise ValueError('Invalid residual or nonzero fallback in ' + mode)
                    current = corrected_boxes(boxes, data['direction'], delta)
                anno = replay(cfg, ds, index, current, data['logits'], data['normalized'])
                if mode == 'original':
                    check_anno(originals[index], anno)
                annos[mode].append(anno)
                errors[mode].append(((current[common_ids, :2] - gt[common, :2]) * directions).sum(axis=1))
                final_iou = box_iou(anno['boxes_lidar'], gt)
                hits[mode].append((score_match(final_iou, anno['score'], 0.7) >= 0)[far])
            if (index + 1) % 100 == 0:
                logger.info('Validation %d/%d', index + 1, len(frames))

    summary = {}
    for mode in modes:
        signed = np.concatenate(errors[mode])
        detection = np.concatenate(hits[mode])
        summary[mode] = dict(matched_for_radial_error=len(signed),
                             radial_mae_m=float(np.abs(signed).mean()) if len(signed) else None,
                             radial_bias_m=float(signed.mean()) if len(signed) else None,
                             gt_40m_plus=len(detection), hits_iou_0_70_40m_plus=int(detection.sum()))
        with (args.out / (mode + '_predictions.pkl')).open('wb') as stream:
            pickle.dump(annos[mode], stream)
        if not cache['partial']:
            message, metrics = ds.evaluation(annos[mode], cfg.CLASS_NAMES)
            (args.out / (mode + '_kitti.txt')).write_text(message, encoding='utf-8')
            dump(args.out / (mode + '_kitti.json'), {key: float(value) for key, value in metrics.items()})
            summary[mode]['moderate_3d_ap_r40'] = float(metrics[METRIC])

    for before, after in (('original', 'local'), ('original', 'ray'), ('local', 'ray')):
        left, right = np.concatenate(hits[before]), np.concatenate(hits[after])
        gained, lost = int((~left & right).sum()), int((left & ~right).sum())
        pair = dict(gained_iou_0_70_40m_plus=gained, lost_iou_0_70_40m_plus=lost, net=gained - lost)
        a, b = summary[before], summary[after]
        if a['radial_mae_m'] is not None:
            pair['radial_mae_delta_m'] = b['radial_mae_m'] - a['radial_mae_m']
        if not cache['partial']:
            pair['moderate_3d_ap_delta'] = b['moderate_3d_ap_r40'] - a['moderate_3d_ap_r40']
        summary[after + '_vs_' + before] = pair
    dump(args.out / 'summary.json', summary)
    protocol['status'] = 'complete'
    dump(args.out / 'protocol.json', protocol)


def positive_int(raw):
    value = int(raw)
    if value < 1:
        raise argparse.ArgumentTypeError('Must be a positive integer')
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command')
    make_cache = commands.add_parser('export')
    make_cache.add_argument('--baseline', type=Path, required=True)
    make_cache.add_argument('--data-root', type=Path, required=True)
    make_cache.add_argument('--subset-dir', type=Path, required=True)
    make_cache.add_argument('--seed', type=int, default=666)
    make_cache.add_argument('--max-frames', type=positive_int, help='Smoke only; limit each split')
    train = commands.add_parser('fit')
    train.add_argument('--cache', type=Path, required=True)
    train.add_argument('--epochs', type=positive_int, default=20)
    train.add_argument('--batch-size', type=positive_int, default=128)
    train.add_argument('--lr', type=float, default=0.001)
    train.add_argument('--seed', type=int, default=666)
    train.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    train.add_argument('--head', choices=('global', 'grid'), default='global',
                       help='Global v17 head or fusion retaining ordered RoI grid positions')
    test = commands.add_parser('evaluate')
    test.add_argument('--cache', type=Path, required=True)
    test.add_argument('--heads', type=Path, required=True)
    for command in (make_cache, train, test):
        command.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if not args.command:
        parser.error('Choose export, fit or evaluate')
    if args.command == 'fit' and (not np.isfinite(args.lr) or args.lr <= 0):
        parser.error('--lr must be positive and finite')
    {'export': export, 'fit': fit, 'evaluate': evaluate}[args.command](args)


if __name__ == '__main__':
    main()
