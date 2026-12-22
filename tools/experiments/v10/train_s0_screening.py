"""Paired BS1 S0 screening: 60 epochs, final checkpoint primary, native detector."""

import argparse
import copy
import json
import os
import pickle
import time
from pathlib import Path

import numpy as np

from .export_g1a import digest, write_json
from .ray_expansion_s0 import ROOT
from .run_s0_group_check import load_lookup
from .run_s0_gpu_smoke import state_digest
from .run_s0_train_capacity import load_project
from .s0_dataset import install, VARIANTS


def observation_epochs(save_tail=False):
    return sorted(set(range(10, 61, 10)) | (set(range(50, 61)) if save_tail else set()))


def validate_effective_config(cfg, expected):
    effective = json.loads(json.dumps(cfg, default=str))
    differences = []
    def compare_values(current, passed, path):
        if isinstance(current, dict) and isinstance(passed, dict):
            for key in sorted(set(current) | set(passed)):
                if key not in current or key not in passed:
                    differences.append(path+'.'+key+' missing in one configuration')
                else:
                    compare_values(current[key], passed[key], path+'.'+key)
        elif current != passed:
            differences.append('{}: current={!r}, P6C={!r}'.format(path, current, passed))
    compare_values(effective, expected, 'cfg')
    if differences:
        raise ValueError('effective configuration differs from passed P6C:\n'+
                         '\n'.join(differences[:10]))
    return effective


def sampler_state(samplers):
    return [copy.deepcopy(dict(sample_groups=s.sample_groups,
                sample_class_num=getattr(s, 'sample_class_num', None))) for s in samplers]


def restore_samplers(samplers, states):
    if len(samplers) != len(states):
        raise ValueError('checkpoint sampler count differs')
    for sampler, state in zip(samplers, states):
        sampler.sample_groups = state['sample_groups']
        if state['sample_class_num'] is not None:
            sampler.sample_class_num = state['sample_class_num']


def evaluate(model, dataset, rng, epoch, output):
    import torch
    from pcdet.models import load_data_to_gpu
    from .evaluate_s0 import metrics
    output.mkdir(parents=True, exist_ok=True)
    saved, cuda_saved = rng.capture(), torch.cuda.get_rng_state_all()
    rng.seed(1024)
    predictions = []
    model.eval()
    try:
        with torch.no_grad():
            for index in range(len(dataset)):
                batch = dataset.collate_batch([dataset[index]])
                load_data_to_gpu(batch)
                pred, _, batch = model(batch)
                predictions.extend(dataset.generate_prediction_dicts(batch, pred, dataset.class_names))
                if (index+1) % 100 == 0:
                    print('eval epoch={} [{}/{}]'.format(epoch, index+1, len(dataset)), flush=True)
                del batch, pred
        with (output/'predictions.pkl').open('wb') as handle:
            pickle.dump(predictions, handle, protocol=4)
        # Return inference memory to the allocator before the CUDA IoU evaluation.
        torch.cuda.empty_cache()
        result, report = metrics(dataset, predictions, detailed=epoch == 60)
        write_json(output/'metrics.json', dict(epoch=epoch, **result))
        (output/'report.txt').write_text(report, encoding='utf-8')
        return result
    finally:
        rng.restore(saved)
        torch.cuda.set_rng_state_all(cuda_saved)
        model.train()


def run(args):
    import torch
    from pcdet.models import build_network, load_data_to_gpu
    from pcdet.datasets.kitti.kitti_dataset_mm import KittiDatasetMM
    from pcdet.utils.common_utils import create_logger
    from tools.train_utils.optimization import build_optimizer, build_scheduler
    if not torch.cuda.is_available():
        raise RuntimeError('real CUDA GPU required')
    torch.cuda.set_device(0)
    p6c = json.loads((args.p6c_dir/'protocol.json').read_text(encoding='utf-8'))
    passed = json.loads((args.p6c_dir/'summary.json').read_text(encoding='utf-8'))
    if (passed['status'] != 'VARIANT_PASS' or p6c['variant'] != args.variant or
            p6c['batch_size'] != 1 or p6c['seed'] != 1024 or p6c['gradient_accumulation_steps'] != 1):
        raise ValueError('requires this variant\'s passed BS1 P6C protocol')
    if digest(args.frozen_lookup) != p6c['frozen_lookup_sha256']:
        raise ValueError('frozen lookup differs from P6C')
    if not args.resume and args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError('use a fresh output directory or explicit --resume')
    cfg, factory, rng = load_project(args.cfg_file, args.data_root)
    cfg.OPTIMIZATION.BATCH_SIZE_PER_GPU = 1
    if cfg.OPTIMIZATION.NUM_EPOCHS != 60 or cfg.OPTIMIZATION.LR != .01 or cfg.CLASS_NAMES != ['Car']:
        raise ValueError('screening freezes 60 epochs, LR=.01, Car-only')
    lookup = load_lookup(args.frozen_lookup)
    rng.seed(1024)
    dataset = factory()
    if dataset.rot_num != 1:
        raise ValueError('native training rot_num must be 1')
    samplers = [s for s in dataset.data_augmentor.data_augmentor_queue if hasattr(s, 'sample_groups')]
    data_rng = rng.capture()
    rng.seed(1024)
    torch.cuda.manual_seed_all(1024)
    torch.backends.cudnn.benchmark = False
    model = build_network(cfg.MODEL, len(cfg.CLASS_NAMES), dataset)
    # TEDMHead prepends input channels to cfg ROI pooling MLPS in place.
    # P6C snapshots its configuration after build_network, so compare at that stage.
    effective = validate_effective_config(cfg, p6c['effective_config'])
    if p6c['init'] == 'checkpoint':
        source = Path(p6c['checkpoint']['path'])
        if digest(source) != p6c['checkpoint']['sha256']:
            raise ValueError('initial checkpoint changed')
        state = torch.load(str(source), map_location='cpu')['model_state']
        if set(state) != set(model.state_dict()):
            raise ValueError('initial detector checkpoint keys differ')
        model._load_state_dict(state, strict=True)
    elif p6c['init'] != 'random':
        raise ValueError('unsupported initialization')
    initial_sha = state_digest(model)
    if initial_sha != p6c['initial_model_sha256']:
        raise ValueError('initial model weights differ from P6C')
    install(dataset, args.variant, lookup, rng)
    model.cuda().train()
    optimizer = build_optimizer(model, cfg.OPTIMIZATION)
    scheduler, warmup = build_scheduler(optimizer, len(dataset), 60, -1, cfg.OPTIMIZATION)
    schedule = warmup if warmup is not None else scheduler
    # Independent validation construction must not consume the training RNG stream.
    saved = rng.capture()
    val = KittiDatasetMM(copy.deepcopy(cfg.DATA_CONFIG), cfg.CLASS_NAMES, training=False,
                        root_path=args.data_root, logger=create_logger())
    rng.restore(saved)
    if val.rot_num != 3 or cfg.DATA_CONFIG.DATA_PROCESSOR[-1].MAX_NUMBER_OF_VOXELS['test'] != 40000:
        raise ValueError('evaluation freezes three native views and center cap 40000')
    install(val, args.variant, lookup, rng)
    source_paths = [Path(__file__), ROOT/'tools/experiments/v10/s0_dataset.py',
        ROOT/'tools/experiments/v10/evaluate_s0.py', ROOT/'tools/experiments/v10/group_trace_s0.py',
        ROOT/'tools/experiments/v10/ray_expansion_s0.py', args.cfg_file,
        ROOT/'tools/cfgs/dataset_configs/kitti_dataset.yaml']
    protocol = dict(stage='S0 screening', variant=args.variant, seed=1024, batch_size=1,
        gradient_accumulation_steps=1, epochs=60, lr=.01, workers=0,
        train_frames=len(dataset), validation_frames=len(val),
        frame_order='RandomState(1024+zero_based_epoch).permutation(dataset length)',
        center_cap_train=16000, final_mm_cap_train=16000 if args.variant == 'A' else 24000,
        center_cap_eval=40000, final_mm_cap_eval=40000 if args.variant == 'A' else 60000,
        rot_num_eval=3, beta=0 if args.variant == 'A' else .5, alpha=1.,
        initial_model_sha256=initial_sha, init=p6c['init'], checkpoint=p6c['checkpoint'],
        frozen_lookup_sha256=digest(args.frozen_lookup), effective_config=effective,
        training_info_sha256={p: digest(args.data_root/p) for p in cfg.DATA_CONFIG.INFO_PATH['train']},
        validation_info_sha256={p: digest(args.data_root/p) for p in cfg.DATA_CONFIG.INFO_PATH['test']},
        source_sha256={str(p): digest(p) for p in source_paths},
        runtime=dict(torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0)),
        selection='Fixed final epoch 60 primary; overall val AP curve at epochs 10,20,30,40,50,60; no best-AP selection.',
        diagnostics='No stage hashes, DB source hashes, group-geometry audits or GPU timing hooks. Group IDs remain only for required augmentation correspondence.',
        interpretation='Paired BS1 screening, not reproduction of historical BS2 recipe. Evaluation 40k->60k runs as part of screening, not an extra gate.')
    observed_epochs = observation_epochs(args.save_tail)
    if args.save_tail:
        protocol['extra_observation_epochs'] = list(range(51, 60))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir/'checkpoints').mkdir(exist_ok=True)
    start_epoch, steps = 0, 0
    latest = args.output_dir/'checkpoints/latest.pth'
    if args.resume:
        old = json.loads((args.output_dir/'protocol.json').read_text(encoding='utf-8'))
        if old != protocol:
            raise ValueError('resume protocol differs; configuration/source/runtime must match')
        checkpoint = torch.load(str(latest), map_location='cpu')
        model.load_state_dict(checkpoint['model_state'], strict=True)
        optimizer.load_state_dict(checkpoint['optimizer_state'])
        start_epoch, steps = checkpoint['epoch'], checkpoint['it']
        if steps != start_epoch*len(dataset):
            raise ValueError('resume is only supported at complete epoch boundaries')
        restore_samplers(samplers, checkpoint['samplers'])
        data_rng = checkpoint['data_rng']
        rng.restore(checkpoint['model_rng'])
        torch.cuda.set_rng_state_all(checkpoint['cuda_rng'])
        del checkpoint
    else:
        write_json(args.output_dir/'protocol.json', protocol)
    epoch_metrics = {}
    # Recover any completed periodic evaluation before continuing training.
    for epoch in (e for e in observed_epochs if e <= start_epoch):
        path = args.output_dir/'eval'/('epoch_'+str(epoch))/'metrics.json'
        if not path.exists():
            if epoch != start_epoch:
                raise ValueError('missing older periodic evaluation: '+str(path))
            epoch_metrics[epoch] = evaluate(model, val, rng, epoch, path.parent)
        else:
            epoch_metrics[epoch] = json.loads(path.read_text(encoding='utf-8'))
    try:
        with (args.output_dir/'epochs.jsonl').open('a', encoding='utf-8') as log:
            for epoch in range(start_epoch, 60):
                begin, losses = time.perf_counter(), []
                for position, index in enumerate(np.random.RandomState(1024+epoch).permutation(len(dataset))):
                    model_rng = rng.capture()
                    rng.restore(data_rng)
                    try:
                        batch = dataset.collate_batch([dataset[int(index)]])
                        data_rng = rng.capture()
                    finally:
                        rng.restore(model_rng)
                    schedule.step(steps)
                    optimizer.zero_grad()
                    load_data_to_gpu(batch)
                    ret, _, _ = model(batch)
                    loss = ret['loss'].mean()
                    if not torch.isfinite(loss).item():
                        raise FloatingPointError('nonfinite training loss')
                    loss.backward()
                    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.OPTIMIZATION.GRAD_NORM_CLIP)
                    if not torch.isfinite(norm).item():
                        raise FloatingPointError('nonfinite gradient norm')
                    optimizer.step()
                    model.update_global_step()
                    steps += 1
                    losses.append(float(loss.item()))
                    if (position+1) % 100 == 0:
                        print('{} epoch={}/60 iter={}/{} loss={:.4f} total_steps={}'.format(
                            args.variant, epoch+1, position+1, len(dataset), losses[-1], steps), flush=True)
                    del batch, loss, ret
                completed = epoch+1
                checkpoint = dict(epoch=completed, it=steps,
                    model_state={k: v.detach().cpu() for k, v in model.state_dict().items()},
                    optimizer_state=optimizer.state_dict(), samplers=sampler_state(samplers),
                    data_rng=data_rng, model_rng=rng.capture(), cuda_rng=torch.cuda.get_rng_state_all())
                temp = latest.with_suffix('.tmp')
                torch.save(checkpoint, str(temp))
                os.replace(str(temp), str(latest))
                if completed in observed_epochs:
                    target = latest.parent/('epoch_'+str(completed)+'.pth')
                    torch.save(checkpoint, str(target))
                del checkpoint
                entry = dict(epoch=completed, total_optimizer_steps=steps,
                             train_loss_mean=float(np.mean(losses)), elapsed_seconds=time.perf_counter()-begin)
                if completed in observed_epochs:
                    result = evaluate(model, val, rng, completed, args.output_dir/'eval'/('epoch_'+str(completed)))
                    epoch_metrics[completed] = result
                    entry['overall_ap'] = result['overall']
                log.write(json.dumps(entry)+'\n')
                log.flush()
                write_json(args.output_dir/'status.json', dict(status='RUNNING', completed_epochs=completed,
                           total_optimizer_steps=steps, variant=args.variant))
    except Exception as error:
        write_json(args.output_dir/'status.json', dict(status='FAIL', variant=args.variant,
                   total_optimizer_steps=steps, error_type=type(error).__name__, error=str(error),
                   resume_note='--resume restarts from the latest complete epoch checkpoint'))
        raise
    final = epoch_metrics[60]
    summary = dict(stage='S0 screening', status='COMPLETE', variant=args.variant,
        epochs=60, total_optimizer_steps=steps, primary_checkpoint='checkpoints/epoch_60.pth',
        initial_model_sha256=initial_sha, final_metrics=final,
        overall_ap_curve={str(epoch): value['overall'] for epoch, value in epoch_metrics.items()})
    if steps != 60*len(dataset):
        raise AssertionError('optimizer step count differs from frozen epoch schedule')
    write_json(args.output_dir/'summary.json', summary)
    write_json(args.output_dir/'status.json', dict(status='COMPLETE', total_optimizer_steps=steps))


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cfg-file', type=Path, default=ROOT/'tools/cfgs/models/kitti/VirConv-T.yaml')
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--frozen-lookup', type=Path, required=True)
    p.add_argument('--p6c-dir', type=Path, required=True, help='passed P6C directory for this variant; freezes initialization')
    p.add_argument('--variant', choices=tuple(VARIANTS), required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--resume', action='store_true', help='resume the latest complete epoch, including sampler/RNG state')
    p.add_argument('--save-tail', action='store_true', help='also save checkpoints and overall validation AP for every epoch 50..60; primary comparison remains epoch 60')
    return p


if __name__ == '__main__':
    run(parser().parse_args())
