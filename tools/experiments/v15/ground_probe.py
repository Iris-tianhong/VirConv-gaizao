"""Export frozen baseline candidates, fit two Z probes, replay original WBF/KITTI eval."""
import argparse
import copy
import hashlib
import json
import pickle
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .ground_probe_data import ground_tokens, partition, shuffled_ground


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def torch_load(path):
    import torch
    # Only load this project's trusted checkpoints.
    try:
        return torch.load(str(path), map_location='cpu', weights_only=False)
    except TypeError:
        return torch.load(str(path), map_location='cpu')


def setup(args):
    from easydict import EasyDict
    from pcdet.config import cfg_from_yaml_file
    from tools.train_kitti_mini2 import attach_subset
    cfg = cfg_from_yaml_file(str(args.baseline/'effective_config.yaml'), EasyDict())
    attach_subset(cfg, args.data_root, args.subset_dir)
    if cfg.CLASS_NAMES != ['Car'] or cfg.MODEL.ROI_HEAD.NAME != 'TEDMHead':
        raise ValueError('Requires Car-only VirConv-T TEDMHead')
    if cfg.MODEL.get('GROUND_WEIGHT', 0):
        raise ValueError('Expected the original baseline, not Ground auxiliary training')
    return cfg


def dataset(cfg, split, logger):
    from pcdet.datasets import build_dataloader
    dc = copy.deepcopy(cfg.DATA_CONFIG)
    dc.DATA_SPLIT['test'] = split
    dc.INFO_PATH['test'] = [str(Path(dc.INFO_PATH['train'][0]).parent/('kitti_infos_'+split+'.pkl'))]
    ds, _, _ = build_dataloader(dc, cfg.CLASS_NAMES, 1, dist=False, workers=0,
                                logger=logger, training=False)
    return ds


def metadata(ds, index):
    fid = str(ds.kitti_infos[index]['point_cloud']['lidar_idx'])
    return dict(batch_size=1, frame_id=[fid], calib=[ds.get_calib(fid)],
                image_shape=np.asarray([ds.kitti_infos[index]['image']['image_shape']]))


def replay(cfg, ds, index, boxes, logits, normalized):
    import torch
    from pcdet.models.detectors.detector3d_template import Detector3DTemplate
    stub = SimpleNamespace(model_cfg=cfg.MODEL, num_class=1,
                           generate_recall_record=Detector3DTemplate.generate_recall_record)
    batch = metadata(ds, index)
    batch.update(batch_box_preds=torch.as_tensor(boxes[None], device='cuda'),
                 batch_cls_preds=torch.as_tensor(logits[None], device='cuda'),
                 cls_preds_normalized=bool(normalized))
    pred, _ = Detector3DTemplate.post_processing(stub, batch)
    return ds.generate_prediction_dicts(batch, pred, cfg.CLASS_NAMES)[0]


def check_anno(a, b):
    for key in ('name', 'score', 'boxes_lidar', 'bbox', 'location', 'dimensions', 'rotation_y'):
        if a[key].shape != b[key].shape:
            raise ValueError('Replay shape differs: '+key)
        if a[key].dtype.kind in 'OUS':
            ok = np.array_equal(a[key], b[key])
        else:
            ok = np.allclose(a[key], b[key], rtol=0, atol=1e-5)
        if not ok:
            raise ValueError('Original postprocessing replay differs: '+key)


def cached_ground(path, raw):
    """Read raw-point aligned Patchwork++ mask; do not use GT-filtered labels."""
    with np.load(str(path), allow_pickle=False) as data:
        mask = data['ground_mask']
        if mask.dtype != np.bool_ or mask.shape != (len(raw),):
            raise ValueError('Invalid ground_mask for raw points: '+str(path))
        if 'ground_idx' in data:
            ids = data['ground_idx']
            if ids.ndim != 1 or ids.dtype.kind not in 'iu':
                raise ValueError('Invalid ground_idx: '+str(path))
            if not np.array_equal(np.sort(ids.astype(np.int64)), np.flatnonzero(mask)):
                raise ValueError('ground_idx disagrees with ground_mask: '+str(path))
        return raw[mask]


def export(args):
    import torch
    from pcdet.models import build_network, load_data_to_gpu
    from pcdet.ops.iou3d_nms import iou3d_nms_utils
    from pcdet.utils import common_utils
    from tools.experiments.v14.g2.diagnose import batches, raw_gt, array_hash
    cfg = setup(args)
    best = json.loads((args.baseline/'best.json').read_text())
    ckpt_path = args.baseline/best['checkpoint']
    checkpoint_hash = sha(ckpt_path)
    if args.expected_sha256 and checkpoint_hash != args.expected_sha256.lower():
        raise ValueError('Checkpoint content differs from the selected local baseline best.pth')
    ckpt = torch_load(ckpt_path)
    if int(ckpt['epoch']) != int(best['epoch']):
        raise ValueError('Checkpoint epoch differs from best.json')
    args.out.mkdir(parents=True, exist_ok=False)
    logger = common_utils.create_logger(str(args.out/'export.log'))
    common_utils.set_random_seed(args.seed)
    ds = dataset(cfg, 'val', logger)
    model = build_network(copy.deepcopy(cfg.MODEL), 1, ds)
    model._load_state_dict(ckpt['model_state'], strict=True)
    del ckpt
    model.cuda().eval().requires_grad_(False)
    status = dict(status='running', best=best, checkpoint_sha256=checkpoint_hash,
                  seed=args.seed, partial=bool(args.max_frames),
                  ground='existing Patchwork++ ground_mask cache; raw point alignment checked; generation provenance supplied by user',
                  ground_cache=str(args.data_root/'training'/'ground_patchworkpp'),
                  feature='mean of reg_layers[0] input over aligned TEDM refinement/TTA stages',
                  intervention='after TEDM branch box averaging, before original postprocessing/WBF',
                  settings=dict(points=64, ring_margin_m=4., min_support=3, correction_limit_m=.3),
                  source_sha256={str(p): sha(p) for p in [Path(__file__), Path(__file__).with_name('ground_probe_data.py'),
                                                       Path('pcdet/models/roi_heads/ted_head.py')]})
    dump(args.out/'protocol.json', status)
    feature_calls = []
    handle = model.roi_head.reg_layers[0].register_forward_pre_hook(
        lambda module, inputs: feature_calls.append(inputs[0].detach().cpu().numpy().copy()))
    identities = []
    try:
        for split in ('train', 'val'):
            ds = dataset(cfg, split, logger)
            folder = args.out/split
            folder.mkdir()
            indices = list(range(len(ds)))[:args.max_frames or None]
            ground_dir = args.data_root/'training'/'ground_patchworkpp'
            missing = [str(ds.kitti_infos[i]['point_cloud']['lidar_idx']) for i in indices
                       if not (ground_dir/(str(ds.kitti_infos[i]['point_cloud']['lidar_idx'])+'.npz')).is_file()]
            if missing:
                raise FileNotFoundError('Missing ground cache frames: '+', '.join(missing[:20]))
            source_annos = []
            for selected, batch in batches(ds, indices, 1, args.seed):
                index = selected[0]
                fid = str(batch['frame_id'][0])
                input_hash = array_hash(batch)
                feature_calls.clear()
                load_data_to_gpu(batch)
                with torch.no_grad():
                    predictions, _, result = model(batch)
                boxes = result['batch_box_preds'][0].detach().cpu().numpy().copy()
                logits = result['batch_cls_preds'][0].detach().cpu().numpy().copy()
                normalized = bool(result['cls_preds_normalized'])
                if len(feature_calls) != cfg.DATA_CONFIG.ROT_NUM:
                    raise ValueError('Unexpected TEDM feature call count')
                if any(f.shape[0] != len(boxes) for f in feature_calls):
                    raise ValueError('Proposal/feature alignment failed')
                features = np.mean(np.stack(feature_calls), axis=0).astype(np.float32)
                if not all(np.isfinite(a).all() for a in (features, boxes, logits)) or np.any(boxes[:, 3:6] < 0):
                    raise ValueError('Invalid cached candidate or feature')
                original = ds.generate_prediction_dicts(result, predictions, cfg.CLASS_NAMES)[0]
                check_anno(original, replay(cfg, ds, index, boxes, logits, normalized))
                source_annos.append(original)
                raw = ds.get_lidar(fid)
                ground_path = ground_dir/(fid+'.npz')
                tokens, mask = ground_tokens(boxes, cached_ground(ground_path, raw))
                gt, difficulty = raw_gt(ds, index)
                target = np.zeros(len(boxes), np.float32)
                positive = np.zeros(len(boxes), bool)
                if len(gt) and len(boxes):
                    with torch.no_grad():
                        bev = iou3d_nms_utils.boxes_iou_bev(torch.from_numpy(boxes).cuda(), torch.from_numpy(gt).cuda()).cpu().numpy()
                    matched = bev.argmax(1)
                    positive = bev.max(1) >= .5
                    target = (gt[matched, 2]-boxes[:, 2]).astype(np.float32)
                prob = logits[:, 0] if normalized else 1/(1+np.exp(-np.clip(logits[:, 0], -80, 80)))
                positive &= prob >= cfg.MODEL.POST_PROCESSING.SCORE_THRESH
                np.savez_compressed(str(folder/(fid+'.npz')), boxes=boxes, logits=logits,
                                    normalized=np.array(normalized), features=features, tokens=tokens, mask=mask,
                                    target=target, positive=positive, gt=gt, difficulty=difficulty)
                identities.append(dict(split=split, frame=fid, input_hash=input_hash,
                                       raw_lidar_sha256=hashlib.sha256(raw.tobytes()).hexdigest(),
                                       ground_cache_sha256=sha(ground_path)))
                if (index+1) % 50 == 0:
                    logger.info('%s %d/%d', split, index+1, len(indices))
                del result, batch, predictions
            with (args.out/(split+'_baseline.pkl')).open('wb') as f:
                pickle.dump(source_annos, f)
            status[split+'_frames'] = len(indices)
    finally:
        handle.remove()
    dump(args.out/'inputs.json', identities)
    # Evaluation needs original postprocessing configuration, never an altered model config.
    with (args.out/'config.pkl').open('wb') as f:
        pickle.dump(cfg, f)
    digest = hashlib.sha256()
    for p in sorted(args.out.glob('*/*.npz')):
        digest.update(str(p.relative_to(args.out)).encode()); digest.update(sha(p).encode())
    status.update(status='complete', cache_sha256=digest.hexdigest(), original_replay_verified=True)
    dump(args.out/'protocol.json', status)


def complete(cache, allow_partial=False):
    p = json.loads((cache/'protocol.json').read_text())
    if p['status'] != 'complete' or (p['partial'] and not allow_partial):
        raise ValueError('Requires complete full cache; partial exports are smoke tests only')
    digest = hashlib.sha256()
    for path in sorted(cache.glob('*/*.npz')):
        digest.update(str(path.relative_to(cache)).encode()); digest.update(sha(path).encode())
    if digest.hexdigest() != p['cache_sha256']:
        raise ValueError('Cache files changed or are missing')
    return p


def fit(args):
    import torch
    from .ground_probe_model import ZProbe
    provenance = complete(args.cache)
    args.out.mkdir(parents=True, exist_ok=False)
    groups = {'fit': [], 'tune': []}
    for p in sorted((args.cache/'train').glob('*.npz')):
        with np.load(str(p)) as d:
            use = d['positive'] & (d['mask'].sum(1) >= 3)
            if use.any():
                groups[partition(p.stem)].append({k: d[k][use] for k in
                                                 ('features', 'boxes', 'tokens', 'mask', 'target')})
    packed = {}
    for name, rows in groups.items():
        if not rows:
            raise ValueError('No supported positives in '+name)
        packed[name] = {k: torch.from_numpy(np.concatenate([r[k] for r in rows])) for k in rows[0]}
    protocol = dict(status='running', cache_sha256=provenance['cache_sha256'], seed=args.seed,
                    epochs=args.epochs, lr=.001, batch_size=256, selection='train-side tune SmoothL1 Z error only',
                    detector_frozen=True, validation_used_for_selection=False,
                    caveat='detector saw both fit/tune frames; holdout applies only to probe fitting',
                    samples={k: len(v['target']) for k, v in packed.items()},
                    model_source_sha256=sha(Path(__file__).with_name('ground_probe_model.py')))
    dump(args.out/'protocol.json', protocol)
    losses = []
    for mode in ('vehicle', 'ground'):
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        model = ZProbe(packed['fit']['features'].shape[1]).cuda()
        optimizer = torch.optim.Adam(model.parameters(), lr=.001)
        rng = np.random.RandomState(args.seed)
        best = float('inf')
        for epoch in range(1, args.epochs+1):
            model.train()
            order = rng.permutation(len(packed['fit']['target']))
            for start in range(0, len(order), 256):
                ids = order[start:start+256]
                b = {k: v[ids].cuda() for k, v in packed['fit'].items()}
                delta = model(b['features'], b['boxes'], b['tokens'], b['mask'], mode == 'ground')
                loss = torch.nn.functional.smooth_l1_loss(delta, b['target'])
                optimizer.zero_grad(); loss.backward(); optimizer.step()
            model.eval()
            total = 0.
            with torch.no_grad():
                for start in range(0, len(packed['tune']['target']), 256):
                    b = {k: v[start:start+256].cuda() for k, v in packed['tune'].items()}
                    delta = model(b['features'], b['boxes'], b['tokens'], b['mask'], mode == 'ground')
                    total += torch.nn.functional.smooth_l1_loss(delta, b['target'], reduction='sum').item()
            total /= len(packed['tune']['target'])
            if not np.isfinite(total):
                raise ValueError('Nonfinite tuning loss')
            losses.append(dict(mode=mode, epoch=epoch, tune_loss=total))
            if total < best:
                best = total
                torch.save(dict(state={k: v.detach().cpu() for k, v in model.state_dict().items()}, feature_dim=packed['fit']['features'].shape[1],
                                epoch=epoch, tune_loss=best, mode=mode, cache_sha256=provenance['cache_sha256']),
                           str(args.out/(mode+'.pth')))
            print(mode, epoch, total, flush=True)
    dump(args.out/'losses.json', losses)
    protocol['status'] = 'complete'
    dump(args.out/'protocol.json', protocol)


def evaluate(args):
    import torch
    from pcdet.ops.iou3d_nms import iou3d_nms_utils
    from pcdet.utils import common_utils
    from .ground_probe_model import ZProbe
    from tools.experiments.v14.g2.diagnostic_metrics import detection_rows, detection_summary, paired_detection, write_csv
    provenance = complete(args.cache, args.smoke)
    if not args.smoke and args.probes is None:
        raise ValueError('--probes required for full evaluation')
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.cache/'config.pkl').open('rb') as f:
        cfg = pickle.load(f)
    logger = common_utils.create_logger(str(args.out/'evaluate.log'))
    ds = dataset(cfg, 'val', logger)
    with (args.cache/'val_baseline.pkl').open('rb') as f:
        original_annos = pickle.load(f)
    models = {}
    if args.probes is not None:
        training = json.loads((args.probes/'protocol.json').read_text())
        if training['status'] != 'complete' or training['cache_sha256'] != provenance['cache_sha256']:
            raise ValueError('Probe/cache mismatch')
        for mode in ('vehicle', 'ground'):
            checkpoint = torch_load(args.probes/(mode+'.pth'))
            if checkpoint['cache_sha256'] != provenance['cache_sha256'] or checkpoint['mode'] != mode:
                raise ValueError('Probe identity mismatch')
            net = ZProbe(checkpoint['feature_dim']).cuda().eval()
            net.load_state_dict(checkpoint['state'], strict=True)
            models[mode] = net
    modes = ['original'] + (['vehicle', 'ground', 'shuffled'] if models else [])
    annos, records = {m: [] for m in modes}, {m: [] for m in modes}
    coverage = {m: dict(candidates=0, supported=0, changed=0, shuffled_donors=0,
                       far_candidates=0, far_supported=0, far_changed=0) for m in modes}
    dump(args.out/'protocol.json', dict(status='running', cache_sha256=provenance['cache_sha256'], smoke=args.smoke))
    with torch.no_grad():
        for index, reference in enumerate(original_annos):
            fid = reference['frame_id']
            if str(ds.kitti_infos[index]['point_cloud']['lidar_idx']) != str(fid):
                raise ValueError('Validation frame order differs')
            with np.load(str(args.cache/'val'/(str(fid)+'.npz'))) as data:
                d = {k: data[k] for k in data.files}
            baseline = replay(cfg, ds, index, d['boxes'], d['logits'], d['normalized'])
            check_anno(reference, baseline)
            for mode in modes:
                boxes = d['boxes'].copy()
                tokens, mask, moved = d['tokens'], d['mask'], 0
                if mode == 'shuffled':
                    tokens, mask, moved = shuffled_ground(tokens, mask, boxes)
                if mode != 'original':
                    net = models['vehicle' if mode == 'vehicle' else 'ground']
                    delta = net(*[torch.from_numpy(x).cuda() for x in (d['features'], boxes, tokens, mask)],
                                use_ground=mode != 'vehicle').cpu().numpy()
                    if not np.isfinite(delta).all():
                        raise ValueError('Nonfinite correction')
                    boxes[:, 2] += delta
                changed = np.sum(boxes[:, 2] != d['boxes'][:, 2])
                coverage[mode]['candidates'] += len(boxes)
                coverage[mode]['supported'] += int(np.sum(mask.sum(1) >= 3))
                coverage[mode]['changed'] += int(changed)
                coverage[mode]['shuffled_donors'] += moved
                far = (d['boxes'][:, 0] >= 50) & (d['boxes'][:, 0] < 70.4)
                coverage[mode]['far_candidates'] += int(far.sum())
                coverage[mode]['far_supported'] += int(np.sum(far & (mask.sum(1) >= 3)))
                coverage[mode]['far_changed'] += int(np.sum(far & (boxes[:, 2] != d['boxes'][:, 2])))
                ann = baseline if mode == 'original' else replay(cfg, ds, index, boxes, d['logits'], d['normalized'])
                annos[mode].append(ann)
                p, g = ann['boxes_lidar'].astype(np.float32), d['gt']
                iou3d = np.zeros((len(p), len(g)), np.float32)
                bev = iou3d.copy()
                if len(p) and len(g):
                    a, b = torch.from_numpy(p).cuda(), torch.from_numpy(g).cuda()
                    iou3d = iou3d_nms_utils.boxes_iou3d_gpu(a, b).cpu().numpy()
                    bev = iou3d_nms_utils.boxes_iou_bev(a, b).cpu().numpy()
                records[mode].extend(detection_rows(str(fid), g, d['difficulty'], p, ann['score'], iou3d, bev,
                                                    cfg.DATA_CONFIG.POINT_CLOUD_RANGE))
            if (index+1) % 100 == 0:
                logger.info('Replay %d/%d', index+1, len(original_annos))
    for mode in modes:
        with (args.out/(mode+'_predictions.pkl')).open('wb') as f:
            pickle.dump(annos[mode], f)
        write_csv(args.out/(mode+'_summary.csv'), detection_summary(records[mode]))
        if mode != 'original':
            write_csv(args.out/(mode+'_paired.csv'), paired_detection(records['original'], records[mode]))
        if not args.smoke:
            message, metrics = ds.evaluation(annos[mode], cfg.CLASS_NAMES)
            (args.out/(mode+'_kitti.txt')).write_text(message, encoding='utf-8')
            dump(args.out/(mode+'_kitti.json'), {k: float(v) for k, v in metrics.items()})
    dump(args.out/'coverage.json', coverage)
    if models:
        write_csv(args.out/'vehicle_vs_ground_paired.csv', paired_detection(records['vehicle'], records['ground']))
    dump(args.out/'protocol.json', dict(status='complete', cache_sha256=provenance['cache_sha256'],
                                        frames=len(original_annos), smoke=args.smoke, replay_verified=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command')
    ex = sub.add_parser('export')
    ex.add_argument('--baseline', type=Path, required=True)
    ex.add_argument('--data-root', type=Path, required=True)
    ex.add_argument('--subset-dir', type=Path, required=True)
    ex.add_argument('--max-frames', type=int, default=0)
    ex.add_argument('--expected-sha256', help='Require exact selected checkpoint identity')
    ex.add_argument('--seed', type=int, default=666)
    tr = sub.add_parser('fit')
    tr.add_argument('--cache', type=Path, required=True)
    tr.add_argument('--seed', type=int, default=666)
    tr.add_argument('--epochs', type=int, default=20)
    ev = sub.add_parser('evaluate')
    ev.add_argument('--cache', type=Path, required=True)
    ev.add_argument('--probes', type=Path)
    ev.add_argument('--smoke', action='store_true')
    for p in (ex, tr, ev):
        p.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if not args.command:
        parser.error('Choose export, fit, or evaluate')
    if getattr(args, 'max_frames', 0) < 0 or getattr(args, 'epochs', 1) < 1:
        parser.error('max-frames must be nonnegative and epochs must be positive')
    {'export': export, 'fit': fit, 'evaluate': evaluate}[args.command](args)


if __name__ == '__main__':
    main()
