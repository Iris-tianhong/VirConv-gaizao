"""A0/A1/A2/A3 fixed-support spatial permutation of a trained B1 Ground Head."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np

from .diagnose import array_hash, batches, dataset_for, load_config
from .diagnostic_metrics import BINS, distribution, write_csv, write_json


VARIANTS = ('z_shuffle', 'feature_shuffle', 'joint_shuffle')


def make_plan(active, head, transform, window_meters, scope='local'):
    """Use the head's BEV cell-center convention; group in original LiDAR XY."""
    y, x = np.nonzero(active)
    xy = np.column_stack((head.x0+(x+.5)*head.dx, head.y0+(y+.5)*head.dy))
    angle, flip, scale = map(float, transform)
    if scale <= 0 or not np.isfinite(transform).all():
        raise ValueError('Invalid branch transform')
    xy /= scale
    if flip:
        xy[:, 1] *= -1
    c, s = np.cos(angle), np.sin(angle)
    xy = xy @ np.array([[c, -s], [s, c]])
    distance = np.searchsorted([0, 30, 50, 70.4], xy[:, 0], side='right')-1
    keys = distance[:, None]
    if scope == 'local':
        if window_meters <= 0:
            raise ValueError('Local window must be positive')
        keys = np.column_stack((keys, np.floor(xy/window_meters).astype(np.int64)))
    elif scope != 'distance':
        raise ValueError('Unknown shuffle scope')
    _, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    order = np.argsort(inverse, kind='mergesort')
    groups = np.split(order, np.cumsum(counts)[:-1]) if len(order) else []
    groups = [g for g in groups if len(g) > 1]
    return dict(y=y, x=x, xy=xy, distance=distance, groups=groups)


def permutation(plan, seed, frame, repeat):
    digest = hashlib.sha256(('{}:{}:{}'.format(seed, frame, repeat)).encode()).digest()
    rng = np.random.RandomState(int.from_bytes(digest[:4], 'little'))
    source = np.arange(len(plan['x']), dtype=np.int64)
    for group in plan['groups']:
        source[group] = rng.permutation(group)
    return source


def permute_bev(bev, plans, sources, feature_channels, variant):
    """Move complete channel vectors, within each frame; leave inactive cells untouched."""
    import torch
    if variant not in VARIANTS:
        raise ValueError(variant)
    output = bev.clone()
    for bi, (plan, source) in enumerate(zip(plans, sources)):
        y = torch.as_tensor(plan['y'], device=bev.device)
        x = torch.as_tensor(plan['x'], device=bev.device)
        src = torch.as_tensor(source, device=bev.device)
        values = bev[bi, y, x]
        if variant in ('feature_shuffle', 'joint_shuffle'):
            output[bi, y, x, :feature_channels] = values[src, :feature_channels]
        if variant in ('z_shuffle', 'joint_shuffle'):
            output[bi, y, x, feature_channels:] = values[src, feature_channels:]
    return output


def query_stencil(head, labels, h, w):
    """Cache exactly the four bilinear queries used by GroundHead.forward."""
    xy = (labels[:, 1:3]-labels.new_tensor([head.x0, head.y0]))/labels.new_tensor([head.dx, head.dy])
    uv = xy-.5
    base = uv.floor().long()
    frac = uv-base
    stencil = []
    for i, j in ((0, 0), (0, 1), (1, 0), (1, 1)):
        ix, iy = base[:, 0]+i, base[:, 1]+j
        ok = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
        weight = (frac[:, 0] if i else 1-frac[:, 0])*(frac[:, 1] if j else 1-frac[:, 1])*ok
        stencil.append((labels[:, 0].long(), iy.clamp(0, h-1), ix.clamp(0, w-1), weight))
    return stencil


def predict_queries(head, bev, stencil):
    pred = head.predict(bev.permute(0, 3, 1, 2).contiguous())[:, 0]
    value = pred.new_zeros(len(stencil[0][0]))
    for bi, iy, ix, weight in stencil:
        value = value+pred[bi, iy, ix]*weight
    return value


def coverage(plan, source, values, feature_channels):
    eligible = np.zeros(len(source), dtype=bool)
    for group in plan['groups']:
        eligible[group] = True
    moved = source != np.arange(len(source))
    feature_changed = np.any(values[source, :feature_channels] != values[:, :feature_channels], axis=1)
    z_changed = np.any(values[source, feature_channels:] != values[:, feature_channels:], axis=1)
    displacement = np.linalg.norm(plan['xy'][source]-plan['xy'], axis=1)
    result = []
    # Include out-of-range bins so every active cell is accounted for.
    for distance in (-1, 0, 1, 2, 3):
        mask = plan['distance'] == distance
        n = int(mask.sum())
        result.append(dict(distance_bin=distance, active=n, eligible=int(eligible[mask].sum()),
                           moved=int(moved[mask].sum()), feature_changed=int(feature_changed[mask].sum()),
                           z_changed=int(z_changed[mask].sum()),
                           moved_fraction=float(moved[mask].mean()) if n else None,
                           displacement_mean=float(displacement[mask].mean()) if n else None,
                           displacement_p90=float(np.percentile(displacement[mask], 90)) if n else None))
    return result


class ErrorStore:
    """Spool only FP32 residuals; exact global P90 without retaining all repeats in RAM."""
    def __init__(self, root):
        self.root, self.streams, self.stats = root, {}, {}

    def add(self, key, error, delta):
        if not len(error):
            return
        if not np.isfinite(error).all() or not np.isfinite(delta).all():
            raise ValueError('Non-finite shuffled prediction')
        if key not in self.streams:
            self.streams[key] = (self.root/('{}-{}-{}.bin'.format(*key))).open('wb')
            self.stats[key] = np.zeros(5, dtype=np.float64)
        error.astype(np.float32).tofile(self.streams[key])
        e, d = error.astype(np.float64), delta.astype(np.float64)
        self.stats[key] += [len(e), np.abs(e).sum(), e.sum(), np.abs(d).sum(), d.sum()]

    def close(self):
        for stream in self.streams.values():
            stream.close()

    def summarize(self):
        self.close()
        rows = []
        for key, (n, absolute, signed, delta_abs, delta_signed) in sorted(self.stats.items()):
            variant, repeat, lo = key
            path = self.root/('{}-{}-{}.bin'.format(*key))
            error = np.memmap(str(path), mode='r', dtype=np.float32)
            if len(error) != int(n):
                raise RuntimeError('Residual spool size mismatch')
            rows.append(dict(variant=variant, repeat=repeat, x_min=lo, count=int(n), mae=absolute/n,
                             p90=float(np.percentile(np.abs(error), 90)), bias=signed/n,
                             mean_abs_prediction_change=delta_abs/n, signed_prediction_change=delta_signed/n))
            del error
        return rows


def record_metrics(store, writer, variant, repeat, labels, reachable, prediction, baseline, scales, frames):
    bi = labels[:, 0].astype(int)
    error = (prediction-labels[:, 3])/scales[bi]
    base_error = (baseline-labels[:, 3])/scales[bi]
    delta = (prediction-baseline)/scales[bi]
    for lo, hi in BINS:
        keep = reachable & (labels[:, 4] >= lo) & (labels[:, 4] < hi)
        store.add((variant, repeat, lo), error[keep], delta[keep])
        for index, frame in enumerate(frames):
            select = keep & (bi == index)
            n = int(select.sum())
            writer.writerow(dict(frame=str(frame), variant=variant, repeat=repeat, x_min=lo, count=n,
                                 mae=float(np.abs(error[select]).mean()) if n else None,
                                 baseline_mae=float(np.abs(base_error[select]).mean()) if n else None,
                                 mae_delta=float((np.abs(error[select])-np.abs(base_error[select])).mean()) if n else None,
                                 bias=float(error[select].mean()) if n else None,
                                 mean_abs_prediction_change=float(np.abs(delta[select]).mean()) if n else None))


def repeat_summary(rows):
    result = []
    baseline = {r['x_min']: r for r in rows if r['variant'] == 'full'}
    for row in rows:
        base = baseline[row['x_min']]
        if row['count'] != base['count']:
            raise RuntimeError('Permutation changed evaluation count')
        row['mae_delta'] = row['mae']-base['mae']
        row['p90_delta'] = row['p90']-base['p90']
        row['bias_delta'] = row['bias']-base['bias']
    for variant in VARIANTS:
        for lo, _ in BINS:
            selected = [r for r in rows if r['variant'] == variant and r['x_min'] == lo]
            for metric in ('mae', 'p90', 'bias', 'mae_delta', 'p90_delta', 'bias_delta', 'mean_abs_prediction_change'):
                result.append(dict(variant=variant, x_min=lo, metric=metric,
                                   **distribution([r[metric] for r in selected])))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--subset-dir', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--checkpoint', choices=('last', 'best'), default='last')
    parser.add_argument('--window-meters', type=float, default=2.)
    parser.add_argument('--scope', choices=('local', 'distance'), default='local')
    parser.add_argument('--repeats', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--seed', type=int, default=666)
    parser.add_argument('--eval-frames', type=int, default=0)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Choose a NEW output directory')
    if min(args.repeats, args.batch_size) < 1 or args.eval_frames < 0 or not np.isfinite(args.window_meters) or args.window_meters <= 0:
        parser.error('Invalid repeat, batch, window or frame count')
    import copy
    import torch
    from pcdet.models import build_network, load_data_to_gpu
    from pcdet.utils import common_utils
    cfg = load_config(args.run, args)
    if cfg.MODEL.get('GROUND_POOLING') != 'mean_z_stats':
        parser.error('Use the existing G2-B1 mean_z_stats run')
    args.out.mkdir(parents=True)
    logger = common_utils.create_logger(str(args.out/'shuffle.log'))
    common_utils.set_random_seed(args.seed)
    dataset = dataset_for(cfg, logger)
    model = build_network(copy.deepcopy(cfg.MODEL), len(cfg.CLASS_NAMES), dataset)
    checkpoint = torch.load(str(args.run/(args.checkpoint+'.pth')), map_location='cpu')
    model._load_state_dict(checkpoint['model_state'], strict=True)
    epoch = int(checkpoint['epoch'])
    del checkpoint
    model.cuda().eval()
    head = model.ground_head
    head.export_samples = True
    protocol = dict(status='running', run=str(args.run), checkpoint=args.checkpoint, epoch=epoch,
                    seed=args.seed, repeats=args.repeats, scope=args.scope, window_meters=args.window_meters,
                    batch_size=args.batch_size, partial=bool(args.eval_frames), data_root=str(args.data_root),
                    subset_dir=str(args.subset_dir),
                    groups='per-frame original LiDAR X band'+(' plus original XY floor(window)' if args.scope == 'local' else '')+'; active cells only',
                    cell_centers='Ground Head XY interpolation convention: x0+(i+.5)*dx; inverse branch-0 scale/flip/rotation',
                    permutation='same mapping for A1/A2/A3; A3 moves paired F/Z jointly; fixed points allowed and measured',
                    distribution='preserves active-cell vector multiset within group, not spatial joint distribution',
                    variants=dict(A0='full', A1='z_shuffle', A2='feature_shuffle', A3='joint_shuffle'),
                    metrics='fixed original labels/reachable; original X bands; scale-restored meters; exact per-repeat pooled P90',
                    temporary_storage='FP32 residual files in own temporary output subdirectory; removed on exit')
    write_json(args.out/'protocol.json', protocol)
    indices = list(range(len(dataset)))
    if args.eval_frames:
        indices = indices[:args.eval_frames]
    signatures = []
    fields = ['frame', 'variant', 'repeat', 'x_min', 'count', 'mae', 'baseline_mae', 'mae_delta', 'bias', 'mean_abs_prediction_change']
    with tempfile.TemporaryDirectory(prefix='residuals_', dir=str(args.out)) as temporary, \
            (args.out/'frames.csv').open('w', newline='', encoding='utf-8-sig') as stream, \
            (args.out/'permutations.jsonl').open('w', encoding='utf-8') as permutations:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        store = ErrorStore(Path(temporary))
        try:
            with torch.no_grad():
                for selected, batch in batches(dataset, indices, args.batch_size, args.seed):
                    signature = dict(frames=list(map(str, batch['frame_id'])), input_hash=array_hash(batch))
                    load_data_to_gpu(batch)
                    # Reproduce the original backbone/TTA path, without unrelated detection heads.
                    for layer in model.module_list:
                        batch = layer(batch)
                        if layer is model.backbone_3d:
                            break
                    sparse = batch['multi_scale_3d_features_mm']['x_conv3']
                    scales_t = batch['transform_param'][:, 0, 2]
                    head(sparse, batch['ground_points'], batch['batch_size'], scales_t)
                    original = head.audit_samples
                    labels, reachable, baseline = original['labels'], original['reachable'], original['prediction']
                    signature['ground_population_hash'] = array_hash({k: original[k] for k in ('labels', 'reachable', 'same')})
                    signatures.append(signature)
                    bev, active = head.pool_bev(sparse, batch['batch_size'])
                    labels_t = torch.as_tensor(labels, device=bev.device)
                    stencil = query_stencil(head, labels_t, bev.shape[1], bev.shape[2])
                    check = predict_queries(head, bev, stencil).cpu().numpy()
                    np.testing.assert_allclose(check, baseline, rtol=0, atol=2e-5)
                    transforms = batch['transform_param'][:, 0].cpu().numpy()
                    scales = scales_t.cpu().numpy()
                    active_np, values = active.cpu().numpy(), bev.cpu().numpy()
                    plans = [make_plan(mask, head, transform, args.window_meters, args.scope)
                             for mask, transform in zip(active_np, transforms)]
                    record_metrics(store, writer, 'full', -1, labels, reachable, baseline, baseline, scales, batch['frame_id'])
                    for repeat in range(args.repeats):
                        sources = [permutation(plan, args.seed, frame, repeat) for plan, frame in zip(plans, batch['frame_id'])]
                        for bi, (plan, source, frame) in enumerate(zip(plans, sources, batch['frame_id'])):
                            permutations.write(json.dumps(dict(frame=str(frame), repeat=repeat,
                                mapping_sha256=hashlib.sha256(source.tobytes()).hexdigest(),
                                coverage=coverage(plan, source, values[bi, plan['y'], plan['x']], sparse.features.shape[1])), allow_nan=False)+'\n')
                        for variant in VARIANTS:
                            changed = permute_bev(bev, plans, sources, sparse.features.shape[1], variant)
                            if not torch.equal(changed[~active], bev[~active]):
                                raise RuntimeError('Inactive cell values changed')
                            prediction = predict_queries(head, changed, stencil).cpu().numpy()
                            record_metrics(store, writer, variant, repeat, labels, reachable, prediction, baseline,
                                           scales, batch['frame_id'])
                    logger.info('Spatial shuffle %d/%d frames', min(len(indices), selected[-1]+1), len(indices))
                    del batch, sparse, bev, changed, active, labels_t, stencil
            rows = store.summarize()
            summary = repeat_summary(rows)
            write_csv(args.out/'metrics.csv', rows)
            write_csv(args.out/'repeat_summary.csv', summary)
        finally:
            store.close()
    write_json(args.out/'inputs.json', signatures)
    protocol.update(status='complete', frames=len(indices))
    write_json(args.out/'protocol.json', protocol)
    logger.info('Spatial shuffle complete: %s', args.out)


if __name__ == '__main__':
    main()
