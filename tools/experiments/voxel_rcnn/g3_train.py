"""One immutable detector forward and one batch of examples for both optimizers."""
import hashlib
import numpy as np
import torch
from torch.utils.data import DataLoader

from .g3_head import GROUPS, Refiner, observations, objective, shift
from .mini_train import BATCH, SEED, seed_all


def digest(tensors):
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def pair(prior, device):
    heads, optim = {}, {}
    for g in GROUPS:
        seed_all(SEED)
        heads[g] = Refiner(prior, g == 'G3-2').to(device)
        optim[g] = torch.optim.AdamW(heads[g].parameters(), lr=.001, weight_decay=.01)
    hashes = {digest(head.parameters()) for head in heads.values()}
    if len(hashes) != 1:
        raise RuntimeError('Paired head initialization differs')
    return heads, optim, hashes.pop()


@torch.no_grad()
def examples(batch, shared):
    boxes = batch['batch_box_preds']
    scores = batch['batch_cls_preds'].sigmoid().reshape(boxes.shape[:2])
    if batch['cls_preds_normalized'] or shared.shape != (scores.numel(), 256):
        raise ValueError('Unexpected G0 head layout')
    ok = (boxes[:,:,3:6] > 0).all(2) & (boxes[:,:,3] > 1.)
    b, j = (ok & (scores >= .3)).nonzero().unbind(1)
    box = boxes[b,j]
    obs, mask = observations(batch['points'], box, b, len(boxes))
    return (b,j), (box, scores[b,j], shared.view(len(boxes),-1,256)[b,j], obs, mask)


@torch.no_grad()
def labels(boxes, batch_indices, gt_boxes):
    from pcdet.ops.iou3d_nms.iou3d_nms_utils import boxes_iou3d_gpu
    matched = torch.zeros_like(boxes)
    iou = boxes.new_zeros(len(boxes))
    for b, gt in enumerate(gt_boxes):
        ids = (batch_indices == b).nonzero().flatten()
        gt = gt[(gt[:,3:6] > 0).all(1), :7].contiguous()
        if len(gt) and len(ids):
            vals, col = boxes_iou3d_gpu(boxes[ids].contiguous(), gt).max(1)
            matched[ids], iou[ids] = gt[col], vals
    return matched, iou


@torch.no_grad()
def correct(batch, head, index, inputs):
    boxes = batch['batch_box_preds'].clone()
    change = boxes.new_zeros(boxes.shape[:2])
    gate = torch.zeros_like(change)
    if len(inputs[0]):
        out = head(*inputs)
        boxes[index] = shift(inputs[0], out['delta'])
        change[index] = out['delta']
        gate[index] = out['gate']*inputs[-1].any(1).float()
    return dict(batch, batch_box_preds=boxes), change, gate


def update(head, optim, inputs, targets):
    optim.zero_grad()
    out = head(*inputs)
    loss, stats = objective(out, inputs[0], inputs[3], inputs[4], *targets)
    if not torch.isfinite(loss).item():
        raise FloatingPointError('Nonfinite G3 loss')
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(head.parameters(), 10.)
    if not torch.isfinite(norm).item():
        raise FloatingPointError('Nonfinite G3 gradient')
    stats['grad_norm'] = float(norm)
    stats['decoder_grad'] = head.decode[-1].weight.grad.norm().item()
    optim.step()
    return stats


def train_epoch(model, shared, train, heads, optim, epoch, smoke):
    from pcdet.models import load_data_to_gpu
    seed_all(SEED+epoch)
    loader = DataLoader(train, batch_size=BATCH, shuffle=True, num_workers=2,
                        collate_fn=train.collate_batch, generator=torch.Generator().manual_seed(SEED+epoch))
    if any(m.training for m in model.modules()) or any(p.requires_grad for p in model.parameters()):
        raise RuntimeError('G0 must remain fully frozen, including BN')
    logs = {g: [] for g in GROUPS}
    seen, hashes = [], []
    expected = 2 if smoke else 1200//BATCH
    torch.cuda.reset_peak_memory_stats()
    for step, batch in enumerate(loader, 1):
        if batch['batch_size'] != BATCH:
            raise RuntimeError('Unexpected training batch')
        seen.extend(batch['frame_id'].tolist())
        load_data_to_gpu(batch)
        gt = batch.pop('gt_boxes')
        with torch.no_grad():
            shared.clear()
            for module in model.module_list:
                batch = module(batch)
            index, inputs = examples(batch, shared.pop())
            if not len(inputs[0]):
                raise RuntimeError('No eligible refined boxes in this training batch')
            targets = labels(inputs[0], index[0], gt)
            hashes.append(digest(index+inputs+targets))
        for g in GROUPS:
            stats = update(heads[g], optim[g], inputs, targets)
            logs[g].append(stats)
            if step == 1 or step % 25 == 0 or step == expected:
                print(g, f'epoch={epoch} step={step}/{expected} batch={BATCH}', stats, flush=True)
        del batch, gt, inputs, targets
        if step == expected:
            break
    if len(seen) != BATCH*expected or len(set(seen)) != len(seen) or not set(seen) <= set(train.sample_id_list):
        raise RuntimeError('Incorrect training IDs or batch count')
    summary = {}
    for g, log in logs.items():
        if len(log) != expected or not any(r['positive'] for r in log) or not any(r['grad_norm'] for r in log):
            raise RuntimeError('Inactive G3 training: '+g)
        if epoch == 1 and log[0]['change_m'] != 0.:
            raise RuntimeError('Initial predictions differ from G0')
        if not smoke and not any(r['decoder_grad'] > 0 for r in log):
            raise RuntimeError('Disconnected decoder: '+g)
        updates = int(optim[g].state[heads[g].output[-1].weight]['step'])
        if updates != epoch*expected:
            raise RuntimeError('AdamW update counter mismatch')
        summary[g] = dict(steps=expected, total_steps=updates, batch_size=BATCH, samples=len(seen),
                          order_hash=hashlib.sha256(' '.join(seen).encode()).hexdigest(),
                          condition_hash=hashlib.sha256(''.join(hashes).encode()).hexdigest(),
                          peak_mb=round(torch.cuda.max_memory_allocated()/2**20,1),
                          means={k:float(np.mean([r[k] for r in log])) for k in log[0]})
    return summary

