"""Fixed KITTI-1200 data and matched, single-GPU RoI fine-tuning."""
import hashlib
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from .surface import SurfaceBranch

TRAIN_HASH = '45a220d7ec2878e896388c32f2abac5379da32afe6c0bcd53ea6a4d35752201f'
VAL_HASH = '657ac4bcc1e156e5b106a4ca18e1f88e012787ea1d2b5d0adeea97fee903fa86'
BATCH = 4
SEED = 666
EPOCHS = 4


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def audit_train(ids, infos, val_ids, db, root):
    digest = hashlib.sha256('\n'.join(ids).encode('ascii')).hexdigest()
    if digest != TRAIN_HASH or len(set(ids)) != 1200 or set(ids).intersection(val_ids):
        raise ValueError('Expected the fixed KITTI-mini 1200 seed1024 train split, disjoint from val')
    if ids != [x['point_cloud']['lidar_idx'] for x in infos]:
        raise ValueError('Mini train infos do not match train IDs')
    allowed = set(ids)
    if not db:
        raise ValueError('Empty Car database')
    for entry in db:
        p = root / entry['path']
        if entry['image_idx'] not in allowed or p.name.split('_')[0] != entry['image_idx']:
            raise ValueError('Non-mini database entry ' + str(p))
        if p.stat().st_size != 16 * entry['num_points_in_gt']:
            raise ValueError('Expected four float32 features per Car point: ' + str(p))
    return digest


def make_train(cfg, root, mini, val_ids):
    from pcdet.datasets.kitti.kitti_dataset import KittiDataset

    class MiniCars(KittiDataset):
        def prepare_data(self, data_dict):
            # Use only the configured augmentations, skipping VirConv scene swapping.
            data = self.data_augmentor.forward(data_dict)
            boxes = data['gt_boxes'][data['gt_names'] == 'Car', :7].astype(np.float32)
            data = dict(points=data['points'], frame_id=data['frame_id'],
                        gt_boxes=np.column_stack((boxes, np.ones(len(boxes), np.float32))))
            return self.data_processor.forward(self.point_feature_encoder.forward(data))

    ids = (mini/'ImageSets/train.txt').read_text().splitlines()
    cfg.INFO_PATH.train = [str(mini/'kitti_infos_train.pkl')]
    cfg.DATA_AUGMENTOR.AUG_CONFIG_LIST[0].DB_INFO_PATH = [str(mini/'kitti_dbinfos_train.pkl')]
    ds = MiniCars(cfg, ['Car'], training=True, root_path=root)
    ds.sample_id_list = ids
    db = ds.data_augmentor.data_augmentor_queue[0].db_infos['Car']
    audit_train(ids, ds.kitti_infos, val_ids, db, root)
    planes = sum((root/'training/planes'/f'{x}.txt').is_file() for x in ids)
    if planes not in (0, len(ids)):
        raise ValueError(f'Partial road planes: {planes}/1200')
    print(f'Mini audit OK: train={len(ds)} DB Car={len(db)} planes={planes} '
          f'batch={BATCH} steps={len(ds)//BATCH}/epoch', flush=True)
    return ds


def setup(model, group):
    model.eval().requires_grad_(False)
    if group == 'G0':
        return None
    head = model.roi_head
    original = list(head.parameters())
    head.requires_grad_(True)
    params = [dict(params=original, lr=1e-4)]
    if group in ('G1-A', 'G1-B'):
        # Attach only after the original checkpoint has passed strict loading.
        head.surface = SurfaceBranch(generate=group == 'G1-B').to(next(head.parameters()).device)
        params.append(dict(params=head.surface.parameters(), lr=1e-3))
    if any(p.requires_grad != name.startswith('roi_head.') for name, p in model.named_parameters()):
        raise RuntimeError('Unexpected trainable parameter outside RoI head')
    return torch.optim.AdamW(params, weight_decay=.01)


def train_step(model, batch, optim):
    optim.zero_grad(set_to_none=True)
    # Frozen RPN stays in eval mode but the head uses TRAIN proposal sampling.
    with torch.no_grad():
        for module in model.module_list[:-1]:
            batch = module(batch)
    head = model.roi_head
    head(batch)
    loss, stats = head.get_loss()
    targets = head.forward_ret_dict
    if hasattr(head, 'surface') and 'score_loss' not in targets:
        raise RuntimeError('Sync voxelrcnn_head.py with the mini experiment')
    if 'score_loss' in targets:
        loss = loss + .2 * targets['score_loss']
        if 'surface_loss' in targets:
            loss = loss + .2 * targets['surface_loss']
        for key in ('score_loss', 'surface_loss', 'supported', 'offset_m', 'residual_norm'):
            if key in targets:
                stats[key] = float(targets[key].detach()) if torch.is_tensor(targets[key]) else targets[key]
    if not torch.isfinite(loss):
        raise FloatingPointError(str(stats))
    loss.backward()
    stats['grad_norm'] = float(torch.nn.utils.clip_grad_norm_(head.parameters(), 10., error_if_nonfinite=True))
    stats['loss'] = loss.item()
    if hasattr(head, 'surface'):
        stats['fusion_grad'] = head.surface.fuse.weight.grad.norm().item()
    optim.step()
    head.forward_ret_dict = None
    return stats


def train_epoch(model, ds, optim, epoch, smoke):
    from pcdet.models import load_data_to_gpu
    seed_all(SEED + epoch)
    # Non-persistent workers start from the same untouched DB sampler each epoch.
    loader = DataLoader(ds, batch_size=BATCH, shuffle=True, num_workers=2, collate_fn=ds.collate_batch,
                        generator=torch.Generator().manual_seed(SEED + epoch))
    model.eval()
    model.roi_head.train()
    if model.module_list[-1] is not model.roi_head or any(m.training for m in model.module_list[:-1]):
        raise RuntimeError('Frozen backbone or module order mismatch')
    seen, log = [], []
    expected = 2 if smoke else 1200 // BATCH
    torch.cuda.reset_peak_memory_stats()
    for step, batch in enumerate(loader, 1):
        if batch['batch_size'] != BATCH:
            raise ValueError('Unexpected batch size')
        seen.extend(batch['frame_id'].tolist())
        load_data_to_gpu(batch)
        stats = train_step(model, batch, optim)
        log.append(stats)
        if step == 1 or step % 25 == 0 or step == expected:
            print(f'epoch={epoch} step={step}/{expected} batch={BATCH}', stats, flush=True)
        del batch
        if step == expected:
            break
    if len(log) != expected or len(set(seen)) != BATCH*expected or not set(seen) <= set(ds.sample_id_list):
        raise ValueError('Incomplete updates or unexpected frame IDs')
    if hasattr(model.roi_head, 'surface'):
        if epoch == 1 and log[0]['residual_norm'] != 0:
            raise RuntimeError('Non-zero initial residual')
        if not any(r['fusion_grad'] > 0 for r in log) or not any(r['residual_norm'] > 0 for r in log):
            raise RuntimeError('Inactive fusion branch')
        if model.roi_head.surface.offset is not None and not sum(r['supported'] for r in log):
            raise RuntimeError('No positive RoI with real surface supervision')
    model.eval()
    return dict(steps=expected, total_steps=epoch*expected, batch_size=BATCH, samples=len(seen),
                order_hash=hashlib.sha256(' '.join(seen).encode()).hexdigest(),
                peak_mb=round(torch.cuda.max_memory_allocated()/2**20, 1),
                means={k: float(np.mean([r[k] for r in log if k in r])) for k in log[0]})
