"""Single-GPU mini training with scheduled validation and epoch-boundary resume."""
import argparse
import csv
import json
import math
import os
import pickle
import random
import shutil
import tempfile
import time
from pathlib import Path


BEST_METRIC = 'Car_3d/moderate_R40'


def load_cache_stats(strategy):
    """Only require cache modules for sampling strategies that use them."""
    def inactive_stats(reset=False):
        return {}

    density_stats = ground_stats = inactive_stats
    if strategy in ('density_far50', 'density_20_40_60', 'density_ground10', 'density_road_mix'):
        from tools.experiments.v12.density_cache import cache_stats
        density_stats = cache_stats
    if strategy == 'density_ground10':
        from tools.experiments.v12.ground_cache import ground_cache_stats
        ground_stats = ground_cache_stats
    return density_stats, ground_stats


def read_pickle(path):
    with open(str(path), 'rb') as stream:
        return pickle.load(stream)


def attach_subset(config, data_root, subset_dir):
    """Only change data paths; do not modify optimization or model settings."""
    paths = {split: subset_dir / ('kitti_infos_' + split + '.pkl') for split in ('train', 'val')}
    infos = {split: read_pickle(path) for split, path in paths.items()}
    ids = {split: [str(x['point_cloud']['lidar_idx']).zfill(6) for x in rows]
           for split, rows in infos.items()}
    if len(ids['train']) != 1200 or len(ids['val']) != 3769:
        raise ValueError('Expected 1200 train / 3769 validation frames')
    for split in ids:
        if len(set(ids[split])) != len(ids[split]):
            raise ValueError('Duplicate IDs in ' + split)
        if (subset_dir / 'ImageSets' / (split + '.txt')).read_text().splitlines() != ids[split]:
            raise ValueError('ImageSets disagrees with infos: ' + split)
    train_ids = set(ids['train'])
    if train_ids.intersection(ids['val']):
        raise ValueError('Train/validation overlap')
    dc = config['DATA_CONFIG']
    dc['DATA_PATH'] = data_root.as_posix()
    dc['DATA_SPLIT'] = {'train': 'train', 'test': 'val'}
    dc['INFO_PATH'] = {'train': [paths['train'].as_posix()], 'test': [paths['val'].as_posix()]}
    for aug in dc['DATA_AUGMENTOR']['AUG_CONFIG_LIST']:
        if 'DB_INFO_PATH' not in aug:
            continue
        replacements = []
        for source in aug['DB_INFO_PATH']:
            path = subset_dir / Path(source).name
            db = read_pickle(path)
            if any(str(row['image_idx']).zfill(6) not in train_ids for rows in db.values() for row in rows):
                raise ValueError('DB contains objects outside the training subset: ' + str(path))
            replacements.append(path.as_posix())
        aug['DB_INFO_PATH'] = replacements
    return {split: len(rows) for split, rows in infos.items()}


def metric_score(metrics, key):
    if key not in metrics:
        raise KeyError('Missing selection metric {}; available: {}'.format(key, sorted(metrics)))
    score = float(metrics[key])
    if not math.isfinite(score):
        raise ValueError('Non-finite selection metric: ' + str(score))
    return score


def replace_best(destination, writer):
    """Finish serializing before atomically replacing the previous best."""
    temporary = destination.with_name(destination.name + '.tmp')
    try:
        writer(temporary)
        os.replace(str(temporary), str(destination))
    finally:
        if temporary.exists():
            temporary.unlink()


def plain(value):
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items() if k != '_BASE_CONFIG_'}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return str(value) if isinstance(value, Path) else value


def read_resume_protocol(checkpoint):
    protocol = json.loads((checkpoint.parent / 'protocol.json').read_text())
    if not (checkpoint.parent / 'effective_config.yaml').is_file():
        raise FileNotFoundError('Resume requires effective_config.yaml next to checkpoint')
    return protocol


def should_validate(epoch):
    return epoch > 40 or (25 < epoch <= 40 and epoch % 2 == 0)


def validate_resume_state(state, epoch_steps, epochs):
    for key in ('model_state', 'optimizer_state', 'epoch', 'it'):
        if key not in state or state[key] is None:
            raise ValueError('Checkpoint missing resume field: ' + key)
    epoch, iteration = int(state['epoch']), int(state['it'])
    if not 0 <= epoch < epochs:
        raise ValueError('Checkpoint has already completed configured epochs or has invalid epoch')
    if iteration != epoch * epoch_steps:
        raise ValueError('Iteration/epoch mismatch; resume requires unchanged batch size and epoch-boundary checkpoint')
    if 'best_score' not in state:
        raise ValueError('Checkpoint missing resume field: best_score')
    if state['best_score'] is None:
        if 'best_epoch' not in state or state['best_epoch'] is not None:
            raise ValueError('Invalid checkpoint best epoch without a score')
    elif not math.isfinite(float(state['best_score'])):
        raise ValueError('Invalid checkpoint best score')
    return epoch, iteration


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cfg-file', default='tools/cfgs/models/kitti/VirConv-T.yaml')
    parser.add_argument('--data-root', type=Path, required=True, help='Original complete KITTI sensor/GT root')
    parser.add_argument('--subset-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--resume', type=Path, help='Resume a trusted best.pth/last.pth into a NEW output directory')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--batch-size', type=int, help='Physical batch size; overrides YAML')
    parser.add_argument('--accumulation-steps', type=int, default=1,
                        help='Microbatches per optimizer update')
    parser.add_argument('--seed', type=int, default=666)
    parser.add_argument('--best-metric', default=BEST_METRIC)
    parser.add_argument('--virtual-sampling', choices=['original', 'random_far50', 'density_far50', 'density_20_40_60', 'density_ground10', 'density_road_mix'],
                        default='original', help='v12 input sampling in BOTH training and validation')
    parser.add_argument('--road-grid-dir', type=Path, help='Offline semantic road BEV grid directory')
    parser.add_argument('--road-geometry-dir', type=Path,
                        help='Enable real-road geometry; combine with --virtual-semantic-dir for D')
    parser.add_argument('--virtual-semantic-dir', type=Path,
                        help='Enable virtual semantics; combine with --road-geometry-dir for D')
    parser.add_argument('--eval-every-epoch', action='store_true',
                        help='Use the original mini baseline validation frequency')
    parser.add_argument('--density-radius', type=float, default=0.6)
    parser.add_argument('--density-cache-dir', type=Path,
                        help='Exact validation density cache; first pass builds it, later epochs reuse it')
    parser.add_argument('--prepare-density-cache-only', action='store_true',
                        help='Populate and verify validation cache, then exit before creating a model')
    parser.add_argument('--lr-schedule', choices=['original', 'v10_cosine'], default='original',
                        help='LR curve only; keep YAML optimizer, batch size, epochs and native momentum schedule')
    parser.add_argument('--pair-mode', choices=['full', 'smoke'], help=argparse.SUPPRESS)
    parser.add_argument('--pair-reference', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.accumulation_steps < 1 or (args.batch_size is not None and args.batch_size < 1):
        parser.error('Batch size and accumulation steps must be positive')
    if args.pair_reference and not args.pair_mode:
        parser.error('--pair-reference requires --pair-mode')
    if args.pair_mode and (args.resume or args.prepare_density_cache_only or
                           args.workers < 1 or args.accumulation_steps != 1):
        parser.error('Paired training requires fresh runs, workers >= 1 and accumulation_steps=1')
    resume_protocol = None
    if args.resume:
        if args.prepare_density_cache_only:
            parser.error('--resume cannot be combined with --prepare-density-cache-only')
        args.resume = Path(os.path.abspath(str(args.resume)))
        if not args.resume.is_file():
            parser.error('Resume checkpoint does not exist: ' + str(args.resume))
        resume_protocol = read_resume_protocol(args.resume)
        args.accumulation_steps = resume_protocol.get('accumulation_steps', 1)
        if (args.batch_size is not None or args.road_geometry_dir is not None
                or args.virtual_semantic_dir is not None or args.eval_every_epoch):
            parser.error('Resume uses the saved batch size, context branch and validation frequency')
        args.cfg_file = str(args.resume.parent / 'effective_config.yaml')
        args.seed = resume_protocol['seed']
        args.best_metric = resume_protocol['best_metric']
        args.virtual_sampling = resume_protocol.get('virtual_sampling', {}).get('strategy', 'original')
        args.density_radius = resume_protocol.get('virtual_sampling', {}).get('radius', .6)
        args.lr_schedule = resume_protocol.get('lr_schedule', {}).get('settings', {}).get('NAME', 'original')
        args.eval_every_epoch = resume_protocol.get('eval_every_epoch', False)
        if args.density_cache_dir is None:
            saved_cache = resume_protocol.get('virtual_sampling', {}).get('validation_cache')
            args.density_cache_dir = Path(saved_cache) if saved_cache else None
    if not math.isfinite(args.density_radius) or args.density_radius <= 0:
        parser.error('--density-radius must be finite and positive')
    if args.density_cache_dir and args.virtual_sampling not in ('density_far50', 'density_20_40_60', 'density_ground10', 'density_road_mix'):
        parser.error('--density-cache-dir requires a density sampling strategy')
    if args.prepare_density_cache_only and not args.density_cache_dir:
        parser.error('--prepare-density-cache-only requires --density-cache-dir')
    for name in ('data_root', 'subset_dir', 'output_dir'):
        setattr(args, name, Path(os.path.abspath(str(getattr(args, name)))))
    if args.output_dir.exists():
        parser.error('Choose a new output directory; existing experiments are never overwritten')

    # Check selected sampling dependencies before spending time training.
    cache_stats, ground_cache_stats = load_cache_stats(args.virtual_sampling)
    import numpy as np
    import torch
    import tqdm
    import yaml
    from tensorboardX import SummaryWriter
    from pcdet.config import cfg, cfg_from_yaml_file, log_config_to_file
    from pcdet.datasets import build_dataloader
    from pcdet.models import build_network, model_fn_decorator
    from pcdet.utils import common_utils
    from tools.eval_utils.eval_utils import eval_one_epoch
    from tools.train_utils.optimization import build_optimizer, build_scheduler
    from tools.train_utils.train_utils import checkpoint_state, train_one_epoch

    cfg_from_yaml_file(args.cfg_file, cfg)
    if args.batch_size is not None:
        cfg.OPTIMIZATION.BATCH_SIZE_PER_GPU = args.batch_size
    if args.road_geometry_dir is not None:
        if cfg.DATA_CONFIG.DATASET != 'KittiDatasetMM' or cfg.MODEL.ROI_HEAD.NAME != 'TEDMHead':
            parser.error('--road-geometry-dir requires KittiDatasetMM and TEDMHead')
        cfg.DATA_CONFIG.ROAD_GEOMETRY_DIR = args.road_geometry_dir.as_posix()
        cfg.MODEL.ROI_HEAD.ROAD_GEOMETRY = dict(MARGIN=4.0, HEIGHT_LIMIT=1.5)
    if args.virtual_semantic_dir is not None:
        if cfg.DATA_CONFIG.DATASET != 'KittiDatasetMM' or cfg.MODEL.ROI_HEAD.NAME != 'TEDMHead':
            parser.error('--virtual-semantic-dir requires KittiDatasetMM and TEDMHead')
        cfg.DATA_CONFIG.VIRTUAL_SEMANTIC_DIR = args.virtual_semantic_dir.as_posix()
        cfg.MODEL.ROI_HEAD.VIRTUAL_SEMANTIC = True
    sizes = attach_subset(cfg, args.data_root, args.subset_dir)
    cfg.DATA_CONFIG.V12_VIRTUAL_SAMPLING = args.virtual_sampling
    cfg.DATA_CONFIG.V12_DENSITY_RADIUS = args.density_radius
    if args.road_grid_dir:
        cfg.DATA_CONFIG.V12_ROAD_GRID_DIR = os.path.abspath(str(args.road_grid_dir))
    if args.virtual_sampling == 'density_road_mix' and not Path(cfg.DATA_CONFIG.get('V12_ROAD_GRID_DIR', '__missing__')).is_dir():
        raise ValueError('density_road_mix requires --road-grid-dir')
    cfg.DATA_CONFIG.V12_DENSITY_CACHE_DIR = (os.path.abspath(str(args.density_cache_dir))
                                            if args.density_cache_dir else None)
    from tools.experiments.v12.lr_schedule import schedule_settings, cosine_learning_rate, LROnlyCosine
    lr_settings = (resume_protocol.get('lr_schedule', {}).get('settings') if resume_protocol else None) or schedule_settings(args.lr_schedule)
    cfg.OPTIMIZATION.MINI_LR_SCHEDULE = lr_settings
    if cfg.OPTIMIZATION.OPTIMIZER != 'adam_onecycle' or cfg.OPTIMIZATION.LR_WARMUP:
        raise ValueError('This entry expects the original adam_onecycle recipe without LR_WARMUP')
    if args.lr_schedule == 'v10_cosine':
        cosine_learning_rate(0, 2, cfg.OPTIMIZATION.NUM_EPOCHS, lr_settings)
    common_utils.set_random_seed(args.seed)
    args.output_dir.mkdir(parents=True)
    logger = common_utils.create_logger(str(args.output_dir / 'train.log'))
    log_config_to_file(cfg, logger=logger)
    with open(str(args.output_dir / 'effective_config.yaml'), 'w') as stream:
        yaml.safe_dump(plain(cfg), stream, default_flow_style=False)
    protocol = dict(seed=args.seed, best_metric=args.best_metric, sizes=sizes,
                    mode='prepare_density_cache_only' if args.prepare_density_cache_only else 'train',
                    cfg_file=args.cfg_file, data_root=str(args.data_root), subset_dir=str(args.subset_dir),
                    workers=args.workers, eval_every_epoch=args.eval_every_epoch,
                    evaluation=('full validation every epoch' if args.eval_every_epoch
                                else 'epochs 26/28/.../40 and 41 onward') + '; ties keep earlier epoch')
    protocol['virtual_sampling'] = dict(
        validation_cache=cfg.DATA_CONFIG.V12_DENSITY_CACHE_DIR,
        cache_policy='exact ordered XYZ + query mask + radius + SciPy version; scores only; train cache disabled',
        strategy=args.virtual_sampling, radius=args.density_radius,
        applies_to='training and all validation TTA branches',
        coordinates='current coordinates after augmentation/TTA and scene swap',
        new_strategy_budget=('10 x bins; x<24:20%, 24<=x<48:40%, x>=48:60%; floor per bin; INPUT_DISCARD_RATE does not set quotas'
                             if args.virtual_sampling in ('density_20_40_60', 'density_ground10') else
                             '10 x bins, far bins x>=48 capped at 50%, no redistribution'),
        new_strategy_range='crop virtual candidates to POINT_CLOUD_RANGE before scoring',
        new_strategy_order='preserve candidate row order; real point stream unchanged')
    if args.virtual_sampling == 'density_ground10':
        protocol['virtual_sampling']['ground_context'] = dict(reserved_fraction=0.1, grid_m=0.5, plane_patch_m=8, virtual_height_m=0.2, real_seed_z=[-3.0, -0.5], fallback='density_20_40_60', implementation='ground_context.py v1')
    if args.virtual_sampling == 'density_road_mix':
        protocol['virtual_sampling']['road_grid_dir'] = cfg.DATA_CONFIG.V12_ROAD_GRID_DIR
        protocol['virtual_sampling']['road_mix'] = 'far50 quota; density in road h=(0.2,3)m; random elsewhere; proportional split per bin'
    protocol['lr_schedule'] = dict(settings=lr_settings, epochs=int(cfg.OPTIMIZATION.NUM_EPOCHS),
                                   optimizer='native adam_onecycle OptimWrapper',
                                   momentum='native OneCycle MOMS/PCT_START; not v10 fixed AdamW betas')
    (args.output_dir / 'protocol.json').write_text(json.dumps(protocol, indent=2))
    batch_size = cfg.OPTIMIZATION.BATCH_SIZE_PER_GPU
    protocol['accumulation_steps'] = args.accumulation_steps
    protocol['effective_batch_size'] = batch_size * args.accumulation_steps
    epochs = cfg.OPTIMIZATION.NUM_EPOCHS
    if args.prepare_density_cache_only:
        from tools.experiments.v12.prepare_validation_cache import prepare_cache
        _, cache_loader, _ = build_dataloader(cfg.DATA_CONFIG, cfg.CLASS_NAMES, batch_size,
                                              False, workers=0, logger=logger, training=False)
        prepare_cache(cache_loader, args.output_dir, logger, progress=tqdm.tqdm)
        return
    train_set, train_loader, _ = build_dataloader(cfg.DATA_CONFIG, cfg.CLASS_NAMES, batch_size,
                                                False, workers=args.workers, logger=logger, training=True)
    _, val_loader, _ = build_dataloader(cfg.DATA_CONFIG, cfg.CLASS_NAMES, batch_size,
                                      False, workers=0, logger=logger, training=False)
    pair = None
    if args.pair_mode:
        from tools.experiments.v15.semclean_pair_training import PairedTraining
        pair = PairedTraining(train_set, batch_size, args.workers, args.seed, args.output_dir,
                              args.pair_reference, args.pair_mode == 'smoke')
        train_loader = pair.loader
        common_utils.set_random_seed(args.seed)
        protocol['paired_mode'] = args.pair_mode
        protocol['evaluation'] = 'epochs 26/28/.../40 and 41-60' if args.pair_mode == 'full' else 'smoke: skipped'
    model = build_network(cfg.MODEL, len(cfg.CLASS_NAMES), train_set).cuda()
    if pair:
        pair.check_initial_state(model)
    if getattr(model, 'ground_head', None) is not None:
        model.ground_report = args.output_dir / 'ground_frames_rank0.jsonl'
    optimizer = build_optimizer(model, cfg.OPTIMIZATION)
    update_steps = (len(train_loader) + args.accumulation_steps - 1) // args.accumulation_steps
    scheduler, _ = build_scheduler(optimizer, update_steps, epochs, -1, cfg.OPTIMIZATION)
    if args.lr_schedule == 'v10_cosine':
        scheduler = LROnlyCosine(scheduler, optimizer, update_steps, epochs, lr_settings)
    protocol['lr_schedule']['steps_per_epoch'] = update_steps
    protocol['lr_schedule']['initial_lr'] = float(optimizer.lr)
    (args.output_dir / 'protocol.json').write_text(json.dumps(protocol, indent=2))
    model_func = model_fn_decorator()
    best_score, best_epoch, iteration = None, None, 0
    best_path = args.output_dir / 'best.pth'
    start_epoch = 0
    if args.resume:
        try:
            restored = torch.load(str(args.resume), map_location='cpu', weights_only=False)
        except TypeError:
            restored = torch.load(str(args.resume), map_location='cpu')
        start_epoch, iteration = validate_resume_state(restored, update_steps, epochs)
        model._load_state_dict(restored['model_state'], strict=True)
        optimizer.load_state_dict(restored['optimizer_state'])
        optimizer.read_defaults()
        # OptimWrapper applies true weight decay outside Adam; serialized Adam WD is zero.
        optimizer.wd = cfg.OPTIMIZATION.WEIGHT_DECAY
        scheduler.step(iteration)
        if restored['best_score'] is not None:
            best_score = float(restored['best_score'])
            best_epoch = int(restored.get('best_epoch', restored['epoch']))
            source_best = args.resume if best_epoch == start_epoch else args.resume.parent / 'best.pth'
            if not source_best.is_file():
                raise FileNotFoundError('Matching historical best checkpoint missing: ' + str(source_best))
            shutil.copy2(str(source_best), str(best_path))
        protocol['resume'] = dict(checkpoint=str(args.resume), completed_epoch=start_epoch,
                                  next_epoch=start_epoch + 1, iteration=iteration,
                                  rng_restored='rng_state' in restored)
        (args.output_dir / 'protocol.json').write_text(json.dumps(protocol, indent=2))
        if best_epoch is not None:
            (args.output_dir / 'best.json').write_text(json.dumps(dict(epoch=best_epoch, metric=args.best_metric, score=best_score, checkpoint='best.pth'), indent=2))
        if 'rng_state' in restored:
            rr = restored['rng_state']
            random.setstate(rr[0]); np.random.set_state(rr[1])
            torch.set_rng_state(rr[2]); torch.cuda.set_rng_state_all(rr[3])
        else:
            logger.warning('Legacy checkpoint has no RNG state; exact uninterrupted reproduction is not guaranteed')
        logger.info('Resume epoch %d -> %d, iteration=%d, next LR=%g', start_epoch, start_epoch+1, iteration, optimizer.lr)
        del restored
    tb = SummaryWriter(log_dir=str(args.output_dir / 'tensorboard'))
    train_epochs = 2 if args.pair_mode == 'smoke' else epochs
    try:
        with tqdm.trange(start_epoch, train_epochs, desc='epochs', dynamic_ncols=True) as tbar:
            for epoch_index in tbar:
                epoch = epoch_index + 1
                torch.cuda.synchronize()
                start = time.perf_counter()
                def train(forward):
                    return train_one_epoch(
                        model, optimizer, train_loader, forward, scheduler, iteration,
                        cfg.OPTIMIZATION, 0, tbar, len(train_loader), None, tb_log=tb,
                        accumulation_steps=args.accumulation_steps)

                if pair:
                    pair.start_epoch(epoch)
                    iteration = pair.train_epoch(train, model_func)
                else:
                    iteration = train(model_func)
                torch.cuda.synchronize()
                train_seconds = time.perf_counter() - start
                lr_last_step = float(optimizer.lr)
                evaluated = args.eval_every_epoch or should_validate(epoch)
                metrics, density_stats, ground_stats = {}, {}, {}
                eval_seconds, improved = 0.0, False
                if evaluated:
                    # Evaluation must not advance the next epoch's training RNG stream.
                    rng = (random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state_all())
                    start = time.perf_counter()
                    try:
                        cache_stats(reset=True)
                        ground_cache_stats(reset=True)
                        common_utils.set_random_seed(args.seed)
                        with tempfile.TemporaryDirectory(prefix='eval_', dir=str(args.output_dir)) as directory:
                            metrics = eval_one_epoch(cfg, model, val_loader, epoch, logger,
                                                     save_to_file=False, result_dir=Path(directory))
                        torch.cuda.synchronize()
                    finally:
                        random.setstate(rng[0])
                        np.random.set_state(rng[1])
                        torch.set_rng_state(rng[2])
                        torch.cuda.set_rng_state_all(rng[3])
                    eval_seconds = time.perf_counter() - start
                    density_stats = cache_stats()
                    ground_stats = ground_cache_stats()
                    logger.info('Validation ground cache: %s', ground_stats)
                    logger.info('Validation density cache: %s', density_stats)
                    metrics = {k: float(v) for k, v in metrics.items()}
                    score = metric_score(metrics, args.best_metric)
                    improved = best_score is None or score > best_score
                    if improved:
                        best_score, best_epoch = score, epoch
                state = checkpoint_state(model, optimizer, epoch, iteration)
                state.update(best_metric=args.best_metric, best_score=best_score,
                             best_epoch=best_epoch, metrics=metrics,
                             virtual_sampling=protocol['virtual_sampling'],
                             lr_schedule=protocol['lr_schedule'],
                             rng_state=(random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state_all()))
                if improved:
                    replace_best(best_path, lambda path: torch.save(state, str(path), _use_new_zipfile_serialization=False))
                replace_best(args.output_dir / 'last.pth', lambda path: torch.save(state, str(path), _use_new_zipfile_serialization=False))
                del state
                entry = dict(epoch=epoch, iteration=iteration, train_seconds=train_seconds,
                             eval_seconds=eval_seconds, evaluated=evaluated, is_best=improved, best_epoch=best_epoch,
                             best_score=best_score, metrics=metrics, lr_last_step=lr_last_step,
                             density_cache=density_stats, ground_cache=ground_stats)
                with open(str(args.output_dir / 'epochs.jsonl'), 'a') as stream:
                    stream.write(json.dumps(entry, allow_nan=False) + '\n')
                if not evaluated:
                    logger.info('Epoch %d: validation skipped, last.pth saved', epoch)
                    tb.flush()
                    continue
                metrics_path = args.output_dir / 'metrics.csv'
                write_header = not metrics_path.exists()
                row = dict(epoch=epoch, train_seconds=train_seconds, eval_seconds=eval_seconds,
                           is_best=improved, lr_last_step=lr_last_step, **metrics)
                with open(str(metrics_path), 'a', newline='') as stream:
                    writer = csv.DictWriter(stream, fieldnames=sorted(row))
                    if write_header:
                        writer.writeheader()
                    writer.writerow(row)
                for key, value in metrics.items():
                    tb.add_scalar('val/' + key, value, epoch)
                tb.flush()
                (args.output_dir / 'best.json').write_text(json.dumps(
                    dict(epoch=best_epoch, metric=args.best_metric, score=best_score, checkpoint='best.pth'), indent=2))
                logger.info('Epoch %d: %s=%.4f; best epoch=%d score=%.4f; replaced=%s',
                            epoch, args.best_metric, score, best_epoch, best_score, improved)
        if pair:
            pair.finish(train_epochs, iteration)
    finally:
        tb.close()


if __name__ == '__main__':
    main()
