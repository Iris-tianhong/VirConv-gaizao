"""P6C: single-GPU native training smoke, no evaluation or saved weights."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from .build_gt_manifest import read_frames
from .export_g1a import digest, write_json
from .group_trace_s0 import Registry, install_group_trace
from .ray_expansion_s0 import ROOT, add_side_voxels, validate_identity
from .run_s0_geometry_check import baseline_block
from .run_s0_group_check import load_lookup
from .run_s0_train_capacity import load_project, describe, array_signature

VARIANTS = {'A': None, 'B': 'fixed', 'C': 'distance_R', 'D': 'distance_r68'}


def active_sites(batch):
    result = {}
    for key, levels in batch.items():
        if key.startswith('multi_scale_3d_features') and isinstance(levels, dict):
            result[key] = {name: int(tensor.indices.shape[0]) if tensor is not None else None
                           for name, tensor in levels.items()}
    return result


def summarize(rows, warmup):
    measured = rows[warmup:]
    if not measured:
        raise ValueError('at least one measured iteration is required')
    metrics = ('data_ms', 'h2d_ms', 'forward_ms', 'backward_ms', 'optimizer_ms',
               'iter_ms', 'observed_wall_ms', 'diagnostics_ms', 'input_voxels', 'input_voxels_mm')
    result = {key: describe([r[key] for r in measured]) for key in metrics}
    result['active_sites'] = {}
    for branch, levels in measured[0]['active_sites'].items():
        result['active_sites'][branch] = {
            level: describe([r['active_sites'][branch][level] for r in measured
                             if r['active_sites'][branch][level] is not None])
            for level in levels}
    result.update(measured_iterations=len(measured), loss_finite=all(r['loss_finite'] for r in rows),
                  grad_finite=all(r['grad_finite'] for r in rows),
                  peak_gpu_allocated_bytes=max(r['peak_allocated_bytes'] for r in rows),
                  peak_gpu_reserved_bytes=max(r['peak_reserved_bytes'] for r in rows))
    return result


def state_digest(model):
    value = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        value.update(name.encode('utf-8'))
        value.update(str(tensor.dtype).encode('ascii'))
        value.update(str(tuple(tensor.shape)).encode('ascii'))
        value.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return value.hexdigest()


def select_expansion(data, capture, registry, variant, size, limits):
    base = baseline_block(data, 0)
    groups = registry.groups(capture['points'], capture['tags'], variant)
    result, stats, _, _ = add_side_voxels(base, groups, size, limits, beta=.5, hard_max=24000)
    n = len(base['coords'])
    validate_identity(base, {k: v[:n] for k, v in result.items()})
    if stats['side_hardware_limited']:
        raise AssertionError('side budget was hardware limited')
    output = dict(data)
    for target, key in [('voxels_mm', 'voxels'), ('voxel_coords_mm', 'coords'),
                        ('voxel_num_points_mm', 'num_points')]:
        output[target] = result[key]
    return output


def run(args):
    if not 1 <= args.iters <= 50 or not 0 <= args.warmup < args.iters:
        raise ValueError('requires 1..50 iterations and warmup < iterations')
    if args.seed != 1024:
        raise ValueError('frozen S0 smoke requires seed=1024')
    if (args.init == 'checkpoint') != (args.checkpoint is not None):
        raise ValueError('--init checkpoint requires --checkpoint; random must omit it')
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError('use a fresh output directory')
    import torch
    from pcdet.models import build_network, load_data_to_gpu
    from tools.train_utils.optimization import build_optimizer, build_scheduler
    if not torch.cuda.is_available():
        raise RuntimeError('P6C requires a real CUDA GPU; no CPU fallback')
    torch.cuda.set_device(0)
    cfg, factory, rng = load_project(args.cfg_file, args.data_root)
    if cfg.CLASS_NAMES != ['Car'] or cfg.OPTIMIZATION.BATCH_SIZE_PER_GPU not in (1, 2):
        raise ValueError('requires the Car-only VirConv-T configuration')
    source_config_batch_size = cfg.OPTIMIZATION.BATCH_SIZE_PER_GPU
    source_config = json.loads(json.dumps(cfg, default=str))
    # The 3080 Ti protocol uses one frame per optimizer step in every variant.
    cfg.OPTIMIZATION.BATCH_SIZE_PER_GPU = 1
    lookup = load_lookup(args.frozen_lookup)
    rng.seed(args.seed)
    dataset = factory()
    frames = read_frames(args.frame_list)
    native_ids = [str(i['point_cloud']['lidar_idx']) for i in dataset.kitti_infos]
    if dataset.rot_num != 1 or dataset.sample_id_list != frames or len(set(native_ids)) != len(frames) or set(native_ids) != set(frames):
        raise ValueError('requires original full training split, rot_num=1')
    indices = {frame: i for i, frame in enumerate(native_ids)}
    order = [frames[i] for i in np.random.RandomState(args.seed).permutation(len(frames))[:args.iters]]
    if len(order) != args.iters:
        raise ValueError('not enough training frames for batch size 1')
    data_rng = rng.capture()
    registry, records, captures = None, [], []
    if VARIANTS[args.variant] is not None:
        registry = Registry(lookup['models'], lookup['fixed_radius_camera_z_m'], dataset.get_calib)
        records, captures, _ = install_group_trace(dataset, registry, rng)
    # Model and CUDA RNG streams start identically in each independent variant process.
    rng.seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    model = build_network(cfg.MODEL, len(cfg.CLASS_NAMES), dataset)
    checkpoint_audit = None
    if args.checkpoint is not None:
        checkpoint = torch.load(str(args.checkpoint), map_location='cpu')
        state = checkpoint['model_state']
        if set(state) != set(model.state_dict()):
            raise ValueError('checkpoint must contain exactly the detector model keys')
        _, loaded = model._load_state_dict(state, strict=True)
        checkpoint_audit = dict(path=str(args.checkpoint), sha256=digest(args.checkpoint),
                                loaded_keys=len(loaded), mode='weights only; fresh optimizer and schedule')
    initial_sha = state_digest(model)
    model.cuda().train()
    optimizer = build_optimizer(model, cfg.OPTIMIZATION)
    scheduler, warmup_scheduler = build_scheduler(optimizer, len(dataset),
        cfg.OPTIMIZATION.NUM_EPOCHS, -1, cfg.OPTIMIZATION)
    scheduler = warmup_scheduler if warmup_scheduler is not None else scheduler
    sites = {}
    def observe_backbone(module, inputs, output):
        sites.clear()
        sites.update(active_sites(output))
    hook = model.backbone_3d.register_forward_hook(observe_backbone)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    protocol = dict(stage='S0-P6C', variant=args.variant, expansion=VARIANTS[args.variant], seed=args.seed,
        batch_size=1, gradient_accumulation_steps=1,
        source_config_batch_size=source_config_batch_size,
        scheduler_iterations_per_epoch=len(dataset),
        iterations=args.iters, warmup=args.warmup, workers=0, training=True,
        precision='FP32; native project training path', center_cap=16000,
        final_mm_cap=16000 if args.variant == 'A' else 24000, beta=0 if args.variant == 'A' else .5,
        init=args.init, initial_model_sha256=initial_sha, checkpoint=checkpoint_audit,
        requested_frames=order, frozen_lookup_sha256=digest(args.frozen_lookup),
        original_config=source_config, effective_config=json.loads(json.dumps(cfg, default=str)),
        runtime=dict(torch=torch.__version__, cuda=torch.version.cuda,
                     gpu=torch.cuda.get_device_name(0), numpy=np.__version__),
        source_sha256={str(p): digest(p) for p in (args.cfg_file, args.frame_list, Path(__file__),
                       ROOT/'tools/experiments/v10/group_trace_s0.py',
                       ROOT/'tools/experiments/v10/ray_expansion_s0.py',
                       ROOT/'pcdet/models/backbones_3d/spconv_backbone.py')},
        timing_note='Serial workers=0. Data includes trace/side audit overhead for B/C/D. CUDA synchronize at stage boundaries. iter_ms sums data/H2D/forward/backward/optimizer, excluding diagnostic scans. observed_wall_ms includes diagnostics. Memory peaks include diagnostics and warmup. No AP, convergence, or saved weights.',
        rng_note='CPU preprocessing stream isolated from detector RNG; identical requested frames and native center hashes must be compared across variants.',
        evaluation_candidate=dict(center_cap=40000, final_mm_cap=60000, implemented=False))
    write_json(args.output_dir/'protocol.json', protocol)
    rows = []
    size = cfg.DATA_CONFIG.DATA_PROCESSOR[-1].VOXEL_SIZE
    limits = cfg.DATA_CONFIG.POINT_CLOUD_RANGE
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    iteration, phase, row = 0, 'data', {}
    try:
        with (args.output_dir/'iterations.jsonl').open('w', encoding='utf-8') as handle:
            for iteration in range(args.iters):
                phase, row = 'data', {}
                wall_start = time.perf_counter()
                start = wall_start
                model_rng = rng.capture()
                rng.restore(data_rng)
                batch_samples, center_hashes, actual_frames = [], [], []
                try:
                    for frame in order[iteration:iteration+1]:
                        if registry is not None:
                            registry.clear()
                            records.clear()
                            captures.clear()
                        data = dataset[indices[frame]]
                        actual_frames.append(str(data['frame_id']))
                        center_hashes.append({k: array_signature(data[k]) for k in
                            ('voxels', 'voxel_coords', 'voxel_num_points', 'voxels_mm',
                             'voxel_coords_mm', 'voxel_num_points_mm')})
                        if registry is not None:
                            data = select_expansion(data, captures[-1], registry, VARIANTS[args.variant], size, limits)
                        batch_samples.append(data)
                    batch = dataset.collate_batch(batch_samples)
                    if batch['batch_size'] != 1:
                        raise AssertionError('P6C requires one frame per batch')
                    data_rng = rng.capture()
                finally:
                    rng.restore(model_rng)
                row = dict(iteration=iteration, warmup=iteration < args.warmup,
                           requested_frames=order[iteration:iteration+1], actual_frames=actual_frames,
                           center_hashes=center_hashes, data_ms=(time.perf_counter()-start)*1000,
                           input_voxels=len(batch['voxels']), input_voxels_mm=len(batch['voxels_mm']))
                scheduler.step(iteration)
                optimizer.zero_grad()
                phase = 'h2d'
                start = time.perf_counter()
                load_data_to_gpu(batch)
                torch.cuda.synchronize()
                row['h2d_ms'] = (time.perf_counter()-start)*1000
                row['before_forward_allocated_bytes'] = torch.cuda.memory_allocated()
                row['before_forward_reserved_bytes'] = torch.cuda.memory_reserved()
                phase = 'forward'
                start = time.perf_counter()
                ret, _, _ = model(batch)
                loss = ret['loss'].mean()
                model.update_global_step()
                torch.cuda.synchronize()
                row['forward_ms'] = (time.perf_counter()-start)*1000
                row['active_sites'] = dict(sites)
                if not sites or any(not all('x_conv'+str(i) in levels and levels['x_conv'+str(i)] is not None
                                          for i in range(1, 5)) for levels in sites.values()):
                    raise AssertionError('missing training x_conv1/2/3/4 active-site measurements')
                check_start = time.perf_counter()
                row['loss_finite'] = bool(torch.isfinite(loss).all().item())
                if not row['loss_finite']:
                    raise FloatingPointError('nonfinite loss at iteration '+str(iteration))
                diagnostic_ms = (time.perf_counter()-check_start)*1000
                phase = 'backward'
                start = time.perf_counter()
                loss.backward()
                torch.cuda.synchronize()
                row['backward_ms'] = (time.perf_counter()-start)*1000
                check_start = time.perf_counter()
                grads = [p.grad for p in model.parameters() if p.grad is not None]
                row['grad_finite'] = bool(grads) and bool(torch.stack([torch.isfinite(g).all() for g in grads]).all().item())
                if not row['grad_finite']:
                    raise FloatingPointError('missing or nonfinite gradients at iteration '+str(iteration))
                diagnostic_ms += (time.perf_counter()-check_start)*1000
                phase = 'optimizer'
                start = time.perf_counter()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.OPTIMIZATION.GRAD_NORM_CLIP)
                if not torch.isfinite(norm).all().item():
                    raise FloatingPointError('nonfinite gradient norm at iteration '+str(iteration))
                optimizer.step()
                torch.cuda.synchronize()
                row['optimizer_ms'] = (time.perf_counter()-start)*1000
                # Detect invalid updates before accepting this iteration.
                check_start = time.perf_counter()
                if not torch.stack([torch.isfinite(p).all() for p in model.parameters()]).all().item():
                    raise FloatingPointError('nonfinite parameter after optimizer step')
                row['diagnostics_ms'] = diagnostic_ms+(time.perf_counter()-check_start)*1000
                row['iter_ms'] = sum(row[k] for k in ('data_ms', 'h2d_ms', 'forward_ms', 'backward_ms', 'optimizer_ms'))
                row['observed_wall_ms'] = (time.perf_counter()-wall_start)*1000
                row['peak_allocated_bytes'] = torch.cuda.max_memory_allocated()
                row['peak_reserved_bytes'] = torch.cuda.max_memory_reserved()
                rows.append(row)
                handle.write(json.dumps(row)+'\n')
                handle.flush()
                print('[{}/{}] {} mm_vox={} fwd={:.1f}ms bwd={:.1f}ms peak={:.2f}GiB'.format(
                    iteration+1, args.iters, args.variant, row['input_voxels_mm'], row['forward_ms'],
                    row['backward_ms'], row['peak_allocated_bytes']/1024**3), flush=True)
                del grads, loss, ret, batch, batch_samples
    except Exception as error:
        failure = dict(stage='S0-P6C', variant=args.variant, status='FAIL',
            completed_iterations=len(rows), failed_iteration=iteration,
            failed_iteration_one_based=iteration+1, failed_phase=phase,
            error_type=type(error).__name__, error=str(error),
            oom='out of memory' in str(error).lower(),
            failed_batch=row, active_sites=dict(sites))
        try:
            failure['gpu_memory'] = dict(allocated_bytes=torch.cuda.memory_allocated(),
                reserved_bytes=torch.cuda.memory_reserved(),
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                total_bytes=torch.cuda.get_device_properties(0).total_memory)
        except Exception as diagnostic_error:
            failure['gpu_memory_query_error'] = str(diagnostic_error)
        write_json(args.output_dir/'summary.json', failure)
        print('P6C FAIL: variant={} iteration={} phase={}; details: {}'.format(
            args.variant, iteration+1, phase, args.output_dir/'summary.json'), flush=True)
        raise
    finally:
        hook.remove()
    summary = dict(stage='S0-P6C', variant=args.variant, status='VARIANT_PASS',
                   completed_iterations=len(rows), oom_or_cuda_errors=0,
                   initial_model_sha256=initial_sha, **summarize(rows, args.warmup))
    write_json(args.output_dir/'summary.json', summary)
    report = ['# P6C '+args.variant, '', 'Status: VARIANT_PASS. Full P6C GO requires A/C plus B/D path checks.',
              '3080 Ti protocol: Batch=1, one optimizer step per frame, no gradient accumulation.',
              'Loss and gradients finite; optimizer steps executed. No AP or loss ranking.', '',
              '| Metric | P50 | P90 |', '|---|---:|---:|']
    for key in ('data_ms', 'iter_ms', 'forward_ms', 'backward_ms', 'input_voxels', 'input_voxels_mm'):
        report.append('| {} | {:.3f} | {:.3f} |'.format(key, summary[key]['p50'], summary[key]['p90']))
    report += ['', 'Peak allocated: {:.3f} GiB; reserved: {:.3f} GiB.'.format(
        summary['peak_gpu_allocated_bytes']/1024**3, summary['peak_gpu_reserved_bytes']/1024**3),
        'Active sites per branch and layer: see summary.json; per-iteration center hashes: iterations.jsonl.',
        protocol['timing_note']]
    (args.output_dir/'report.md').write_text('\n'.join(report)+'\n', encoding='utf-8')


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cfg-file', type=Path, default=ROOT/'tools/cfgs/models/kitti/VirConv-T.yaml')
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--frame-list', type=Path, required=True)
    p.add_argument('--frozen-lookup', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--variant', choices=tuple(VARIANTS), required=True)
    p.add_argument('--init', choices=('random', 'checkpoint'), required=True)
    p.add_argument('--checkpoint', type=Path, help='exact detector model_state, weights only; no optimizer resume')
    p.add_argument('--seed', type=int, default=1024)
    p.add_argument('--iters', type=int, default=30)
    p.add_argument('--warmup', type=int, default=5)
    return p


if __name__ == '__main__':
    run(parser().parse_args())
