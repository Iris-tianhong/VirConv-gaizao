"""Single-GPU BEV screen. Run from VirConv root."""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .backbones import BACKBONES
from ..checkpoint import DEFAULT, SHA256, load_checked
from ..diagnostics import write_csv
from ..evaluate import check_split, save_summary, VAL_COUNT
from ..mini_train import make_train, seed_all, BATCH, SEED, TRAIN_HASH, VAL_HASH
from ..run_mini import evaluate

GROUPS = ('original', 'base', *BACKBONES)
STEPS = 1200 // BATCH
EPOCHS = 20
MILESTONES = (6, 12, EPOCHS)


def factor(step):
    total = EPOCHS * STEPS
    warm = total // 20
    if step <= warm:
        return .1 + .9 * step / warm
    return .01 + .495 * (1 + math.cos(math.pi * (step-warm)/(total-warm)))


def build(ds, name):
    from ..model import CarVoxelRCNN, read_config
    seed_all(SEED)
    cfg = read_config().MODEL
    if name != 'original':
        cfg.DENSE_HEAD.LOSS_CONFIG.LOSS_WEIGHTS.loc_weight = 2.5
        cfg.ROI_HEAD.LOSS_CONFIG.LOSS_WEIGHTS.rcnn_corner_weight = 1.5
    model = CarVoxelRCNN(cfg, 1, ds)
    print('Strict load before BEV reset', load_checked(model, DEFAULT))
    model.eval().requires_grad_(False)
    old = model.backbone_2d
    seed_all(SEED)
    new = BACKBONES[name]() if name in BACKBONES else type(old)(cfg.BACKBONE_2D, input_channels=256)
    model.module_list[model.module_list.index(old)] = new
    model.backbone_2d = new
    model.dense_head.requires_grad_(True)
    model.roi_head.requires_grad_(True)
    model.cuda()
    opt = torch.optim.AdamW([
        dict(params=module.parameters(), peak=lr, lr=lr)
        for module, lr in [(new, .003), (model.dense_head, .0003), (model.roi_head, .0001)]
    ], weight_decay=.02)
    return model, opt


def train_epoch(model, ds, opt, epoch, smoke):
    from pcdet.models import load_data_to_gpu
    seed_all(SEED + epoch)
    loader = DataLoader(ds, batch_size=BATCH, shuffle=True, collate_fn=ds.collate_batch,
                        generator=torch.Generator().manual_seed(SEED + epoch), num_workers=2)
    model.train()
    model.backbone_3d.eval()
    model.vfe.eval()
    model.map_to_bev_module.eval()
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    ids, sums = [], {}
    count = 100 if smoke else STEPS
    for i, batch in enumerate(loader, 1):
        if batch['batch_size'] != BATCH:
            raise RuntimeError('Unexpected batch size')
        ids.extend(batch['frame_id'])
        load_data_to_gpu(batch)
        step = (epoch-1)*STEPS+i
        for group in opt.param_groups:
            group['lr'] = group['peak'] * factor(step)
        opt.zero_grad(set_to_none=True)
        ret, logs, _ = model(batch)
        loss = ret['loss']
        if not torch.isfinite(loss):
            raise FloatingPointError(logs)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 10.)
        if not math.isfinite(float(norm)):
            raise FloatingPointError('Gradient norm')
        if i == 1:
            if tuple(batch['st_features_2d'].shape) != (BATCH, 256, 200, 176):
                raise ValueError('BEV shape mismatch')
            for group in opt.param_groups:
                if not any(p.grad is not None and p.grad.detach().abs().max().item() > 0
                           for p in group['params']):
                    raise RuntimeError('Inactive optimizer group')
        opt.step()
        model.update_global_step()
        logs.update(loss=loss.item(), grad_norm=float(norm))
        for k, v in logs.items():
            sums[k] = sums.get(k, 0.) + float(v)
        if i == 1 or i % 25 == 0:
            print('epoch', epoch, 'update', step, 'lr', [g['lr'] for g in opt.param_groups], logs)
        if i == count:
            break
    if len(ids) != count*BATCH or len(set(ids)) != len(ids) or not set(ids) <= set(ds.sample_id_list):
        raise ValueError('Incomplete mini epoch')
    if any(int(opt.state[g['params'][0]]['step']) != step for g in opt.param_groups):
        raise RuntimeError('Unexpected AdamW update count')
    return dict(epoch=epoch, steps=count, total_steps=step, batch=BATCH, samples=len(ids),
                order_hash=hashlib.sha256('\n'.join(ids).encode()).hexdigest(),
                seconds=round(time.monotonic()-start, 2),
                peak_mb=round(torch.cuda.max_memory_allocated()/2**20, 1),
                means={k: v/count for k, v in sums.items()})


def validate(folder, val, model, spec, history):
    epoch = len(history)
    run = dict(spec, epoch=epoch, frames=VAL_COUNT)
    info, (cars, _) = evaluate(folder, val, model, run, {}, False)
    report = (folder/'metrics.txt').read_text(encoding='utf8').split('Car AP_R40@0.70, 0.70, 0.70:')[1]
    bev = next(l for l in report.splitlines() if l.strip().startswith('bev '))
    timing = json.loads((folder/'timing.json').read_text())
    diag = info['diagnostic']
    row = dict(group=spec['group'], epoch=epoch, updates=history[-1]['total_steps'], batch=BATCH,
               **info['car_3d_iou_070']['R40'], bev_moderate=float(bev.split(',')[1]),
               rpn70=diag['roi_coverage_07'], refined70=diag['refined_coverage_07'],
               params=sum(p.numel() for p in model.parameters()),
               bev_params=sum(p.numel() for p in model.backbone_2d.parameters()),
               peak_mb=max(x['peak_mb'] for x in history),
               train_seconds=round(sum(x['seconds'] for x in history), 2),
               eval_ms_frame=round(1000*timing['seconds']/VAL_COUNT, 2))
    for lo, hi in [(0, 20), (20, 40), (40, float('inf'))]:
        hits = [int(r['hit']) for r in cars if lo <= r['x_m'] < hi]
        row['recall_from_'+str(lo)] = sum(hits)/len(hits) if hits else None
    save_summary(folder/'result.json', row)
    print('RESULT', row)


def run(args, name, train, val):
    root = args.out/name
    root.mkdir(parents=True, exist_ok=True)
    model, opt = build(val, name)
    spec = dict(group=name, seed=SEED, batch=BATCH, train_hash=TRAIN_HASH, val_hash=VAL_HASH,
                pretrained=SHA256, epochs=EPOCHS, smoke=args.smoke,
                loc=2. if name == 'original' else 2.5, corner=1. if name == 'original' else 1.5,
                peak_lr=[g['peak'] for g in opt.param_groups], weight_decay=.02)
    print(spec)
    if args.smoke:
        stats = train_epoch(model, train, opt, 1, True)
        save_summary(root/'train.json', stats)
        print(stats)
        # Random BEV can have no confident detections yet. Check raw predictions.
        from pcdet.models import load_data_to_gpu
        model.eval()
        with torch.no_grad():
            for i in range(2):
                fid = val.sample_id_list[i]
                points, calib = val.get_lidar(fid), val.get_calib(fid)
                shape = val.kitti_infos[i]['image']['image_shape']
                fov = val.get_fov_flag(calib.lidar_to_rect(points[:, :3]), shape, calib)
                sample = val.prepare_data(dict(frame_id=fid, points=points[fov], calib=calib))
                batch = val.collate_batch([sample])
                load_data_to_gpu(batch)
                _, _, data = model(batch)
                boxes = data['batch_box_preds']
                if boxes.shape != (1, 100, 7) or not torch.isfinite(boxes).all():
                    raise RuntimeError('Invalid proposals')
        print('Smoke passed', name)
        return
    latest = root/'latest.pth'
    history = []
    if latest.exists():
        saved = torch.load(str(latest), map_location='cpu')
        if saved['spec'] != spec:
            raise ValueError('Incompatible checkpoint')
        model.load_state_dict(saved['model'], strict=True)
        opt.load_state_dict(saved['optim'])
        history = saved['history']
        del saved
    elif any(root.glob('epoch_*/train.json')):
        raise RuntimeError('Use a new folder or restore latest.pth')
    for epoch in range(max(1, len(history)), args.until+1):
        folder = root/f'epoch_{epoch:02d}'
        folder.mkdir(exist_ok=True)
        if epoch > len(history):
            history.append(train_epoch(model, train, opt, epoch, False))
            tmp = root/'latest.tmp'
            torch.save(dict(spec=spec, model=model.state_dict(), optim=opt.state_dict(),
                            history=history), tmp)
            tmp.replace(latest)
        stats = history[-1]
        save_summary(folder/'train.json', stats)
        baseline = args.out/'original'/folder.name/'train.json'
        if baseline.exists() and json.loads(baseline.read_text())['order_hash'] != stats['order_hash']:
            raise RuntimeError('Different train order')
        if epoch in MILESTONES and not (folder/'result.json').exists():
            torch.save(model.state_dict(), folder/'model.pth')
            validate(folder, val, model, spec, history)
    rows = [json.loads(p.read_text()) for p in sorted(args.out.glob('*/epoch_*/result.json'))]
    write_csv(args.out/'comparison.csv', rows)


def main():
    parser = argparse.ArgumentParser()
    for key in ('data-root', 'mini', 'out'):
        parser.add_argument('--'+key, required=True, type=Path)
    parser.add_argument('--groups', nargs='+', choices=GROUPS, default=GROUPS)
    parser.add_argument('--until', type=int, choices=MILESTONES, default=6)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    from pcdet.datasets.kitti.kitti_dataset import KittiDataset
    from ..model import read_config
    val = KittiDataset(read_config().DATA_CONFIG, ['Car'], training=False, root_path=args.data_root)
    if (check_split(val.sample_id_list, val.kitti_infos) != VAL_HASH or
            (args.mini/'ImageSets/val.txt').read_text().splitlines() != val.sample_id_list):
        raise ValueError('Wrong KITTI validation split')
    train = make_train(read_config().DATA_CONFIG, args.data_root, args.mini.resolve(), val.sample_id_list)
    for name in args.groups:
        run(args, name, train, val)
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
