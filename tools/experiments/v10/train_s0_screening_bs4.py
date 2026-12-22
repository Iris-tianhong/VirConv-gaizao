"""Separate FP32 BS4 S0 recipe: seed 1024, AdamW, short warmup then cosine."""

import argparse
import copy
import inspect
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from .export_g1a import digest, write_json
from .ray_expansion_s0 import ROOT
from .run_s0_group_check import load_lookup
from .run_s0_gpu_smoke import state_digest
from .run_s0_train_capacity import load_project
from .s0_dataset import install, VARIANTS
from .train_s0_screening import evaluate, observation_epochs, sampler_state, restore_samplers

RECIPE = 's0_bs4_adamw_cosine_v1'
OPTIMIZATION = dict(BATCH_SIZE_PER_GPU=4, NUM_EPOCHS=60, OPTIMIZER='adamw',
    LR=.003, MIN_LR=.00003, WARMUP_START_LR=.0003, WARMUP_EPOCHS=3,
    BETAS=[.9, .99], EPS=1e-8, WEIGHT_DECAY=.01, GRAD_NORM_CLIP=10.)


def steps_per_epoch(frame_count):
    if frame_count < 4 or frame_count % 4:
        raise ValueError('BS4 requires a training frame count divisible by four; no silent dropping/padding')
    return frame_count // 4


def learning_rate(step, epoch_steps):
    """LR used for this zero-based optimizer step, including exact endpoints."""
    total = OPTIMIZATION['NUM_EPOCHS'] * epoch_steps
    warmup = OPTIMIZATION['WARMUP_EPOCHS'] * epoch_steps
    start, peak, minimum = (OPTIMIZATION[key] for key in ('WARMUP_START_LR', 'LR', 'MIN_LR'))
    if epoch_steps < 1 or not 0 <= step < total:
        raise ValueError('optimizer step outside the frozen 60-epoch schedule')
    if step < warmup:
        return start + (peak-start) * step / (warmup-1)
    progress = (step-warmup) / (total-warmup-1)
    return minimum + .5 * (peak-minimum) * (1.+math.cos(math.pi*progress))


def batch_indices(frame_count, epoch):
    steps_per_epoch(frame_count)
    order = np.random.RandomState(1024+epoch).permutation(frame_count)
    return order.reshape(-1, 4)


def training_batch(dataset, indices, rng, data_rng):
    """Four independent augmented frames, native collation, isolated data RNG."""
    model_rng = rng.capture()
    rng.restore(data_rng)
    try:
        batch = dataset.collate_batch([dataset[int(index)] for index in indices])
        next_data_rng = rng.capture()
    finally:
        rng.restore(model_rng)
    if batch['batch_size'] != 4:
        raise AssertionError('native collate did not produce a real four-frame batch')
    return batch, next_data_rng


def load_checkpoint(path):
    # Only load your own trusted initialization / training checkpoints.
    import torch
    options = dict(map_location='cpu')
    if 'weights_only' in inspect.signature(torch.load).parameters:
        options['weights_only'] = False  # Full checkpoint includes NumPy/Python RNG state.
    return torch.load(str(path), **options)


def atomic_save(value, path):
    import torch
    temporary = path.with_suffix('.tmp')
    torch.save(value, str(temporary))
    os.replace(str(temporary), str(path))


def restore_epoch_log(path, checkpoint):
    """Checkpoint owns the epoch log row, including a crash before log append."""
    rows = []
    if path.exists():
        for line in path.read_text(encoding='utf-8').splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue  # Interrupted final write; authoritative row is in checkpoint.
            if row['epoch'] < checkpoint['epoch']:
                rows.append(row)
    rows.append(checkpoint['epoch_log'])
    if [row['epoch'] for row in rows] != list(range(1, checkpoint['epoch']+1)):
        raise ValueError('missing or duplicate older epoch logs; restore epochs.jsonl from server')
    temporary = path.with_suffix('.tmp')
    temporary.write_text(''.join(json.dumps(row)+'\n' for row in rows), encoding='utf-8')
    os.replace(str(temporary), str(path))


def run(args):
    import torch
    import spconv
    from easydict import EasyDict
    from pcdet.models import build_network, load_data_to_gpu
    from pcdet.datasets.kitti.kitti_dataset_mm import KittiDatasetMM
    from pcdet.utils.common_utils import create_logger

    if args.smoke_iters < 0 or (args.smoke_iters and args.resume):
        raise ValueError('smoke uses a fresh separate directory and cannot resume')
    if not args.resume and args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError('use a fresh output directory or explicit --resume')
    if not torch.cuda.is_available():
        raise RuntimeError('real CUDA GPU required')
    torch.cuda.set_device(0)
    cfg, factory, rng = load_project(args.cfg_file, args.data_root)
    if cfg.CLASS_NAMES != ['Car']:
        raise ValueError('S0 freezes Car-only detection')
    # Replace only this in-memory optimization section; do not edit BS1 or YAML.
    cfg.OPTIMIZATION = EasyDict(copy.deepcopy(OPTIMIZATION))
    lookup = load_lookup(args.frozen_lookup)
    rng.seed(1024)
    dataset = factory()
    if dataset.rot_num != 1:
        raise ValueError('native training must use one view')
    epoch_steps = steps_per_epoch(len(dataset))
    if args.smoke_iters > epoch_steps:
        raise ValueError('smoke must fit in the first epoch')
    samplers = [s for s in dataset.data_augmentor.data_augmentor_queue if hasattr(s, 'sample_groups')]
    data_rng = rng.capture()
    rng.seed(1024)
    torch.cuda.manual_seed_all(1024)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = build_network(cfg.MODEL, len(cfg.CLASS_NAMES), dataset)
    effective = json.loads(json.dumps(cfg, default=str))
    if args.init_checkpoint:
        initial = load_checkpoint(args.init_checkpoint)
        if (initial.get('stage') != 'S0 BS4 initialization' or initial.get('seed') != 1024 or
                initial.get('effective_config') != effective):
            raise ValueError('requires the shared untrained BS4 initialization, not a trained checkpoint')
        model.load_state_dict(initial['model_state'], strict=True)
        if state_digest(model) != initial['initial_model_sha256']:
            raise ValueError('initialization checksum differs')
        del initial
    initial_sha = state_digest(model)
    install(dataset, args.variant, lookup, rng)
    model.cuda().train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate(0, epoch_steps),
        betas=tuple(OPTIMIZATION['BETAS']), eps=OPTIMIZATION['EPS'],
        weight_decay=OPTIMIZATION['WEIGHT_DECAY'])

    saved = rng.capture()
    val = KittiDatasetMM(copy.deepcopy(cfg.DATA_CONFIG), cfg.CLASS_NAMES, training=False,
                        root_path=args.data_root, logger=create_logger())
    rng.restore(saved)
    if val.rot_num != 3 or cfg.DATA_CONFIG.DATA_PROCESSOR[-1].MAX_NUMBER_OF_VOXELS['test'] != 40000:
        raise ValueError('evaluation freezes three native views and center cap 40000')
    install(val, args.variant, lookup, rng)
    sources = [Path(__file__), args.cfg_file, ROOT/'tools/cfgs/dataset_configs/kitti_dataset.yaml']
    sources += [ROOT/'tools/experiments/v10'/name for name in (
        'train_s0_screening.py', 's0_dataset.py', 'group_trace_s0.py', 'ray_expansion_s0.py',
        'run_s0_train_capacity.py', 'run_s0_geometry_check.py', 'run_s0_group_check.py',
        'run_s0_gpu_smoke.py', 'export_g1a.py', 'build_gt_manifest.py',
        'calibration_g1b.py', 'evaluate_s0.py')]
    sources += sorted((ROOT/'pcdet').rglob('*.py'))
    db_infos = {p for aug in cfg.DATA_CONFIG.DATA_AUGMENTOR.AUG_CONFIG_LIST
                for p in aug.get('DB_INFO_PATH', [])}
    observed = observation_epochs(args.save_tail)
    protocol = dict(stage='S0 screening', recipe=RECIPE, variant=args.variant, seed=1024,
        batch_size=4, gradient_accumulation_steps=1, epochs=60, lr=.003, workers=0,
        optimization=OPTIMIZATION, steps_per_epoch=epoch_steps, train_frames=len(dataset),
        validation_frames=len(val), frame_order='RandomState(1024+zero_based_epoch).permutation; adjacent groups of four',
        center_cap_train=16000, final_mm_cap_train=16000 if args.variant == 'A' else 24000,
        center_cap_eval=40000, final_mm_cap_eval=40000 if args.variant == 'A' else 60000,
        rot_num_eval=3, evaluation_batch_size=1, beta=0 if args.variant == 'A' else .5, alpha=1.,
        initial_model_sha256=initial_sha, init='shared seed1024 untrained initialization',
        frozen_lookup_sha256=digest(args.frozen_lookup), effective_config=effective,
        training_info_sha256={p: digest(args.data_root/p) for p in cfg.DATA_CONFIG.INFO_PATH['train']},
        validation_info_sha256={p: digest(args.data_root/p) for p in cfg.DATA_CONFIG.INFO_PATH['test']},
        db_info_sha256={p: digest(args.data_root/p) for p in sorted(db_infos)},
        source_sha256={str(p): digest(p) for p in sources},
        runtime=dict(torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0),
                     python=sys.version.split()[0], numpy=np.__version__, spconv=spconv.__version__,
                     cudnn=torch.backends.cudnn.version(), precision='FP32', tf32=False, cudnn_benchmark=False),
        selection='Fixed final epoch 60 primary; no best-AP selection.',
        observation_epochs=observed, smoke_iters=args.smoke_iters,
        interpretation='New paired BS4 optimizer recipe, not an isolated optimizer ablation against old BS1.')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir/'checkpoints').mkdir(exist_ok=True)
    latest = args.output_dir/'checkpoints/latest.pth'
    log_path = args.output_dir/'epochs.jsonl'
    start_epoch, steps = 0, 0
    if args.resume:
        old = json.loads((args.output_dir/'protocol.json').read_text(encoding='utf-8'))
        if old != protocol:
            raise ValueError('resume protocol differs; keep source/configuration/runtime/flags unchanged')
        checkpoint = load_checkpoint(latest)
        start_epoch, steps = checkpoint['epoch'], checkpoint['it']
        if not 1 <= start_epoch <= 60 or steps != start_epoch*epoch_steps:
            raise ValueError('resume requires a complete BS4 epoch checkpoint')
        model.load_state_dict(checkpoint['model_state'], strict=True)
        optimizer.load_state_dict(checkpoint['optimizer_state'])
        restore_samplers(samplers, checkpoint['samplers'])
        data_rng = checkpoint['data_rng']
        rng.restore(checkpoint['model_rng'])
        torch.cuda.set_rng_state_all(checkpoint['cuda_rng'])
        restore_epoch_log(log_path, checkpoint)
        del checkpoint
    else:
        write_json(args.output_dir/'protocol.json', protocol)
        atomic_save(dict(stage='S0 BS4 initialization', seed=1024, effective_config=effective,
            initial_model_sha256=initial_sha,
            model_state={k: v.detach().cpu() for k, v in model.state_dict().items()}),
            args.output_dir/'checkpoints/initial.pth')

    epoch_metrics = {}
    try:
        for epoch in (e for e in observed if e <= start_epoch):
            path = args.output_dir/'eval'/('epoch_'+str(epoch))/'metrics.json'
            if path.exists():
                epoch_metrics[epoch] = json.loads(path.read_text(encoding='utf-8'))
            elif epoch == start_epoch:
                epoch_metrics[epoch] = evaluate(model, val, rng, epoch, path.parent)
            else:
                raise ValueError('missing older periodic evaluation: '+str(path))
        with log_path.open('a', encoding='utf-8') as log:
            for epoch in range(start_epoch, 60):
                begin = time.perf_counter()
                losses, norms, rates, voxels, components = [], [], [], [], defaultdict(list)
                torch.cuda.reset_peak_memory_stats()
                for position, indices in enumerate(batch_indices(len(dataset), epoch)):
                    batch, data_rng = training_batch(dataset, indices, rng, data_rng)
                    lr = learning_rate(steps, epoch_steps)
                    for group in optimizer.param_groups:
                        group['lr'] = lr
                    optimizer.zero_grad(set_to_none=True)
                    voxels.append(int(batch['voxels_mm'].shape[0]))
                    load_data_to_gpu(batch)
                    ret, tb, _ = model(batch)
                    loss = ret['loss'].mean()
                    if not torch.isfinite(loss).item():
                        raise FloatingPointError('nonfinite training loss')
                    loss.backward()
                    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), OPTIMIZATION['GRAD_NORM_CLIP'])
                    if not torch.isfinite(norm).item():
                        raise FloatingPointError('nonfinite gradient norm')
                    optimizer.step()
                    model.update_global_step()
                    steps += 1
                    losses.append(float(loss.item()))
                    norms.append(float(norm.item()))
                    rates.append(lr)
                    for key, value in tb.items():
                        if 'loss' in key:
                            scalar = float(value.item() if hasattr(value, 'item') else value)
                            if not math.isfinite(scalar):
                                raise FloatingPointError('nonfinite loss component '+key)
                            components[key].append(scalar)
                    if args.smoke_iters or (position+1) % 100 == 0:
                        print('{} BS4 epoch={}/60 iter={}/{} lr={:.7g} loss={:.4f} grad={:.3f} mm_vox={} peak={:.2f}GiB'.format(
                            args.variant, epoch+1, position+1, epoch_steps, lr, losses[-1], norms[-1],
                            voxels[-1], torch.cuda.max_memory_allocated()/2**30), flush=True)
                    del batch, loss, ret, tb, norm
                    if args.smoke_iters and steps == args.smoke_iters:
                        write_json(args.output_dir/'summary.json', dict(status='SMOKE_PASS', recipe=RECIPE,
                            variant=args.variant, batch_size=4, steps=steps, loss_finite=True, grad_finite=True,
                            initial_model_sha256=initial_sha, max_mm_voxels_per_batch=max(voxels),
                            peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                            peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30))
                        print('SMOKE_PASS; formal training must use a new directory', flush=True)
                        return
                completed = epoch+1
                entry = dict(epoch=completed, total_optimizer_steps=steps, train_loss_mean=float(np.mean(losses)),
                    loss_components_mean={k: float(np.mean(v)) for k, v in components.items()},
                    lr_first=rates[0], lr_last=rates[-1], lr_min=min(rates), lr_max=max(rates),
                    grad_norm_mean=float(np.mean(norms)), grad_norm_p90=float(np.percentile(norms, 90)),
                    grad_norm_max=max(norms), grad_clip_fraction=float(np.mean(np.asarray(norms)>10.)),
                    mm_voxels_per_batch_mean=float(np.mean(voxels)), mm_voxels_per_batch_max=max(voxels),
                    peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                    peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
                    elapsed_seconds=time.perf_counter()-begin)
                checkpoint = dict(epoch=completed, it=steps, recipe=RECIPE, epoch_log=entry,
                    model_state={k: v.detach().cpu() for k, v in model.state_dict().items()},
                    optimizer_state=optimizer.state_dict(), samplers=sampler_state(samplers),
                    data_rng=data_rng, model_rng=rng.capture(), cuda_rng=torch.cuda.get_rng_state_all())
                atomic_save(checkpoint, latest)
                if completed in observed:
                    atomic_save(checkpoint, latest.parent/('epoch_'+str(completed)+'.pth'))
                del checkpoint
                log.write(json.dumps(entry)+'\n')
                log.flush()  # Keep loss/gradient diagnostics even if evaluation fails.
                if completed in observed:
                    epoch_metrics[completed] = evaluate(model, val, rng, completed,
                        args.output_dir/'eval'/('epoch_'+str(completed)))
                write_json(args.output_dir/'status.json', dict(status='RUNNING', completed_epochs=completed,
                           total_optimizer_steps=steps, variant=args.variant))
    except Exception as error:
        write_json(args.output_dir/'status.json', dict(status='FAIL', variant=args.variant,
            total_optimizer_steps=steps, error_type=type(error).__name__, error=str(error),
            resume_note='--resume replays from latest complete epoch; use the same flags'))
        raise
    if steps != 60*epoch_steps:
        raise AssertionError('optimizer step count differs from frozen BS4 schedule')
    write_json(args.output_dir/'summary.json', dict(stage='S0 screening', recipe=RECIPE, status='COMPLETE',
        variant=args.variant, epochs=60, batch_size=4, total_optimizer_steps=steps,
        primary_checkpoint='checkpoints/epoch_60.pth', initial_model_sha256=initial_sha,
        final_metrics=epoch_metrics[60],
        overall_ap_curve={str(e): value['overall'] for e, value in epoch_metrics.items()}))
    write_json(args.output_dir/'status.json', dict(status='COMPLETE', total_optimizer_steps=steps))


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cfg-file', type=Path, default=ROOT/'tools/cfgs/models/kitti/VirConv-T.yaml')
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--frozen-lookup', type=Path, required=True)
    p.add_argument('--variant', choices=tuple(VARIANTS), required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--init-checkpoint', type=Path, help='shared untrained initial.pth produced by this BS4 entry')
    p.add_argument('--resume', action='store_true', help='resume this recipe from latest complete epoch')
    p.add_argument('--save-tail', action='store_true', help='also evaluate/save every epoch 50..60')
    p.add_argument('--smoke-iters', type=int, default=0, help='optional short real BS4 check; use separate output')
    return p


if __name__ == '__main__':
    run(parser().parse_args())
