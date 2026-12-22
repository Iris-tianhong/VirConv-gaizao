"""Run G0 then three matched fine-tunes, with one forward per validation frame."""
import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch

from .checkpoint import DEFAULT, load_checked, SHA256
from .diagnostics import capture_frame, diagnose, compare, write_csv
from .evaluate import check_split, infer, parse_ap, save_summary, VAL_COUNT
from .mini_train import (make_train, setup, train_epoch, seed_all, BATCH, SEED,
                         EPOCHS, TRAIN_HASH, VAL_HASH)

GROUPS = ('G0', 'G0-FT', 'G1-A', 'G1-B')


def save_pickle(path, obj):
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as stream:
        pickle.dump(obj, stream, protocol=4)
    tmp.replace(path)


def evaluate(folder, ds, model, run, references, smoke):
    cache = folder/'predictions.pkl'
    summary = folder/'summary.json'
    n = run['frames']
    if cache.exists():
        with cache.open('rb') as stream:
            saved, results, stages = pickle.load(stream)
        if saved != run:
            raise ValueError('Incompatible prediction cache in ' + str(folder))
        print('Reusing predictions', cache, flush=True)
    else:
        if model is None:
            raise FileNotFoundError(cache)
        stages = []
        def capture(fid, batch, result):
            stages.append(capture_frame(fid, batch, result))
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        results = infer(ds, model.eval(), n, capture=capture)
        run_info = dict(seconds=round(time.monotonic()-start, 2),
                        inference_peak_mb=round(torch.cuda.max_memory_allocated()/2**20, 1))
        save_pickle(cache, (run, results, stages))
        save_summary(folder/'timing.json', run_info)
        print('Predictions saved', cache, run_info, flush=True)
    for records in (results, stages):
        if [r['frame_id'] for r in records] != ds.sample_id_list[:n]:
            raise ValueError('Missing or misordered validation frames')
    if not any(len(r['score']) for r in results):
        raise ValueError('Empty predictions')
    for r, s in zip(results, stages):
        if not np.array_equal(r['boxes_lidar'], s['refined'][s['final_ids']]):
            raise ValueError('Final boxes do not match refined candidates')
    diag, rows, fp = diagnose(folder, stages, ds.kitti_infos[:n])
    current = (rows, fp)
    paired = {k: compare(folder, k, base, current) for k, base in references.items()}
    ap = None
    if not smoke:
        report, metrics = ds.evaluation(results, ['Car'])
        (folder/'metrics.txt').write_text(report, encoding='utf8')
        ap = parse_ap(report, metrics)
    info = dict(run=run, status='smoke_ok' if smoke else 'complete', car_3d_iou_070=ap,
                diagnostic=diag, diagnostic_fp=sum(map(len, fp.values())), paired=paired)
    save_summary(summary, info)
    print(folder, info['status'], 'R40', ap and ap['R40'], 'diagnostic', diag, 'paired', paired, flush=True)
    return info, current


def run_group(args, ds, train, group, refs, orders, table):
    from .model import CarVoxelRCNN, read_config

    seed_all(SEED)
    model = optim = None
    if not args.eval_only:
        model = CarVoxelRCNN(read_config().MODEL, 1, ds)
        audit = load_checked(model, args.ckpt)
        print(group, 'Strict load OK', audit, flush=True)
        model.cuda()
        optim = setup(model, group)
        print('Trainable parameters:', sum(p.numel() for p in model.parameters() if p.requires_grad),
              'LR:', [g['lr'] for g in optim.param_groups] if optim else [], flush=True)
    epochs = [0] if group == 'G0' else range(1, (1 if args.smoke else EPOCHS) + 1)
    for ep in epochs:
        folder = args.out/group/f'epoch_{ep:02d}'
        folder.mkdir(parents=True, exist_ok=True)
        run = dict(group=group, epoch=ep, seed=SEED, batch=BATCH if ep else 0,
                   train_hash=TRAIN_HASH if ep else None, val_hash=VAL_HASH,
                   frames=16 if args.smoke else VAL_COUNT, pretrained=SHA256)
        if ep:
            checkpoint = folder/'roi.pth'
            if args.eval_only:
                stats = json.loads((folder/'train.json').read_text(encoding='utf8'))
            elif checkpoint.exists():
                saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
                if saved['run'] != run:
                    raise ValueError('Checkpoint mismatch: ' + str(checkpoint))
                model.roi_head.load_state_dict(saved['roi'], strict=True)
                optim.load_state_dict(saved['optim'])
                stats = saved['stats']
                print('Restored', checkpoint, flush=True)
                del saved
            else:
                if (folder/'predictions.pkl').exists():
                    raise RuntimeError('Missing checkpoint for existing cache. Use --eval-only.')
                stats = train_epoch(model, train, optim, ep, args.smoke)
                tmp = checkpoint.with_suffix('.tmp')
                torch.save(dict(run=run, roi=model.roi_head.state_dict(), optim=optim.state_dict(),
                                stats=stats), tmp)
                tmp.replace(checkpoint)
            if not args.eval_only:
                save_summary(folder/'train.json', stats)
            if orders.setdefault(ep, stats['order_hash']) != stats['order_hash']:
                raise ValueError('Mismatched train order')
            print(group, 'epoch', ep, stats, flush=True)
        previous = {k: v for (k, e), v in refs.items() if e == 0 or e == ep}
        info, output = evaluate(folder, ds, model, run, previous, args.smoke)
        if group != 'G1-B':
            refs[group, ep] = output
        ap = info['car_3d_iou_070']
        row = dict(group=group, epoch=ep, steps=stats['total_steps'] if ep else 0,
                   batch=run['batch'], R40_easy=ap['R40']['easy'] if ap else '',
                   R40_moderate=ap['R40']['moderate'] if ap else '',
                   R40_hard=ap['R40']['hard'] if ap else '', diagnostic_fp=info['diagnostic_fp'],
                   **{k: v for k, v in info['diagnostic'].items() if k not in ('group', 'bin')})
        for key in GROUPS[:-1]:
            change = info['paired'].get(key, {})
            for field in ('rescued', 'lost', 'new_fp', 'removed_fp', 'up70', 'down70'):
                row[f'{field}_vs_{key}'] = change.get(field, '')
        table.append(row)
        write_csv(args.out/'comparison.csv', table)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--mini', type=Path, required=True)
    parser.add_argument('--ckpt', type=Path, default=DEFAULT)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true', help='2 steps per train group, 16 validation frames, no AP')
    parser.add_argument('--eval-only', action='store_true', help='Rebuild reports from this run without model forwards')
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('Use the VirConv CUDA environment including for KITTI IoU')
    from pcdet.datasets.kitti.kitti_dataset import KittiDataset
    from .model import read_config

    cfg = read_config()
    ds = KittiDataset(cfg.DATA_CONFIG, ['Car'], training=False, root_path=args.data_root)
    if check_split(ds.sample_id_list, ds.kitti_infos) != VAL_HASH:
        raise ValueError('Unexpected KITTI val split')
    if not args.eval_only:
        if (args.mini/'ImageSets/val.txt').read_text().splitlines() != ds.sample_id_list:
            raise ValueError('Different mini validation IDs')
        train = make_train(read_config().DATA_CONFIG, args.data_root, args.mini.resolve(), ds.sample_id_list)
    else:
        train = None
    print('GPU', torch.cuda.get_device_name(0), 'torch', torch.__version__, 'val', len(ds),
          'smoke', args.smoke, flush=True)
    table, refs, orders = [], {}, {}
    for group in GROUPS:
        run_group(args, ds, train, group, refs, orders, table)
        torch.cuda.empty_cache()
    print('Finished', len(table), 'evaluations:', args.out/'comparison.csv', flush=True)


if __name__ == '__main__':
    main()
