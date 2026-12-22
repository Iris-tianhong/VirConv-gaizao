"""Train and evaluate the attached/Detached G1-SemClean pair in a fresh directory."""
import argparse
import copy
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from tools.experiments.v14.g2.diagnostic_metrics import write_json
from tools.experiments.v15.semclean_pair_training import file_sha256
from tools.train_kitti_mini2 import BEST_METRIC, should_validate


def pair_configs(config):
    model = config['MODEL']
    if (config['CLASS_NAMES'] != ['Car'] or model['BACKBONE_3D']['NAME'] != 'VirConv8x'
            or model.get('GROUND_POOLING', 'mean') != 'mean'
            or model.get('GROUND_WEIGHT') != .05
            or model.get('GROUND_DETACH_FEATURES', False) is not False
            or config['DATA_CONFIG'].get('GROUND_LABEL_DIR') != 'g1_labels_semclean_train'
            or config['OPTIMIZATION']['NUM_EPOCHS'] != 60
            or config['OPTIMIZATION']['BATCH_SIZE_PER_GPU'] != 4):
        raise ValueError('Expected the saved 60-epoch, batch-4 G1-SemClean effective configuration')
    attached, detached = copy.deepcopy(config), copy.deepcopy(config)
    attached['MODEL']['GROUND_DETACH_FEATURES'] = False
    detached['MODEL']['GROUND_DETACH_FEATURES'] = True
    return attached, detached


def check_training(run, smoke, detached):
    epochs, steps = (2, 2) if smoke else (60, 300)
    rows = [json.loads(line) for line in (run / 'epochs.jsonl').read_text().splitlines()]
    expected = [(epoch, epoch * steps, should_validate(epoch)) for epoch in range(1, epochs + 1)]
    if [(r['epoch'], r['iteration'], r['evaluated']) for r in rows] != expected:
        raise RuntimeError('Unexpected training epoch, update count or validation schedule: {}'.format(run))
    grad = json.loads((run / 'paired_gradients.json').read_text())
    virtual_connected = [bool(grad['ground/grad_connected_vir_conv{}'.format(i)]) for i in (1, 2, 3)]
    if (grad['ground/detach_features'] != int(detached) or grad['ground/grad_head'] <= 0
            or grad['ground/grad_connected_real']
            or virtual_connected != [not detached] * 3):
        raise RuntimeError('Unexpected Ground gradient routing: {}'.format(run))
    metrics = None
    if not smoke:
        late = [r['metrics'][BEST_METRIC] for r in rows[-20:]]
        if not all(math.isfinite(v) for v in late):
            raise RuntimeError('Non-finite late Moderate AP: {}'.format(run))
        metrics = dict(epoch60=late[-1], mean_41_60=sum(late) / len(late))
    return dict(epochs=epochs, steps=epochs * steps, moderate_ap=metrics,
                last_sha256=file_sha256(run / 'last.pth'),
                batch_trace_sha256=file_sha256(run / 'paired_batches.jsonl'))


def far_summary(csv_path):
    with csv_path.open(newline='', encoding='utf-8-sig') as stream:
        far = {row['mode']: row for row in csv.DictReader(stream)
               if row['population'] == 'all_car' and float(row['x_min']) == 50.}
    hit, bev = far['3d_0.7'], far['bev_0.7']
    gt, both = int(hit['gt']), int(hit['both'])
    attached_only, detached_only = int(hit['left_only']), int(hit['right_only'])
    common_z = bev['common_z_mae_delta']
    return dict(gt=gt, attached_hits=both + attached_only, detached_hits=both + detached_only,
                attached_only=attached_only, detached_only=detached_only,
                attached_minus_detached_hits=attached_only - detached_only,
                attached_minus_detached_recall_pp=100. * (attached_only - detached_only) / gt if gt else None,
                common_bev_gt=int(bev['both']),
                attached_minus_detached_common_bev_z_mae_mm=-1000. * float(common_z) if common_z else None)


def check_eval_replay(main, replay):
    import numpy as np

    summary = {}
    for name in ('semclean', 'detach'):
        original = json.loads((main / name / 'eval_inputs.json').read_text())
        repeated = json.loads((replay / name / 'eval_inputs.json').read_text())
        if original[:len(repeated)] != repeated:
            raise RuntimeError('Validation input replay differs for {}'.format(name))
        frames = [frame for batch in repeated for frame in batch['frames']]
        if len(frames) != 8:
            raise RuntimeError('Expected 8 replay frames for {}'.format(name))
        changed = []
        for frame in frames:
            path = Path(name) / 'detections' / (frame + '.npz')
            with np.load(str(main / path), allow_pickle=False) as before, np.load(str(replay / path), allow_pickle=False) as after:
                if any(not np.array_equal(before[key], after[key]) for key in ('predictions', 'scores')):
                    changed.append(frame)
        summary[name] = dict(frames=len(frames), changed_frames=changed)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--semclean-config', required=True, type=Path, help='Saved G1-SemClean effective_config.yaml')
    parser.add_argument('--data-root', required=True, type=Path)
    parser.add_argument('--subset-dir', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--seed', type=int, default=666)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--smoke', action='store_true', help='Two epochs of two batches per arm; evaluate only 8 frames')
    args = parser.parse_args(argv)
    if args.out.exists() or args.workers < 1 or not 0 <= args.seed < 2 ** 32 - 3769:
        parser.error('Use a new output directory, positive workers and a valid uint32 seed')

    import yaml

    source = yaml.safe_load(args.semclean_config.read_text(encoding='utf-8'))
    configs = pair_configs(source)
    root = Path(__file__).resolve().parents[3]
    out = args.out.resolve()
    out.mkdir(parents=True)
    protocol_path = out / 'protocol.json'
    protocol = dict(status='running', partial=args.smoke, seed=args.seed, workers=args.workers,
                    semclean_config=str(args.semclean_config.resolve()),
                    semclean_config_sha256=file_sha256(args.semclean_config),
                    data_root=str(args.data_root.resolve()), subset_dir=str(args.subset_dir.resolve()),
                    clip='original global gradient clipping; Ground Head gradients still included')
    sources = (
        'tools/train_kitti_mini2.py',
        'tools/train_utils/train_utils.py',
        'tools/experiments/v14/g2/diagnose.py',
        'tools/experiments/v14/g2/diagnostic_metrics.py',
        'tools/experiments/v15/semclean_pair.py',
        'tools/experiments/v15/semclean_pair_training.py',
        'pcdet/models/detectors/voxel_rcnn.py',
        'pcdet/models/detectors/ground_head.py',
    )
    protocol['source_sha256'] = {name: file_sha256(root / name) for name in sources}
    write_json(protocol_path, protocol)
    env = dict(os.environ, PYTHONHASHSEED=str(args.seed), PYTHONUNBUFFERED='1')
    data_args = ['--data-root', protocol['data_root'], '--subset-dir', protocol['subset_dir']]

    def run(module, flags):
        subprocess.run([sys.executable, '-m', module] + flags, cwd=str(root), env=env, check=True)

    runs = [out / 'semclean', out / 'detach']
    train_mode = 'smoke' if args.smoke else 'full'
    for index, (config, destination) in enumerate(zip(configs, runs)):
        cfg_path = out / (destination.name + '.yaml')
        cfg_path.write_text(yaml.safe_dump(config, default_flow_style=False), encoding='utf-8')
        flags = data_args + ['--cfg-file', str(cfg_path), '--output-dir', str(destination),
                             '--seed', str(args.seed), '--workers', str(args.workers),
                             '--batch-size', '4', '--pair-mode', train_mode]
        if index:
            flags += ['--pair-reference', str(runs[0])]
        run('tools.train_kitti_mini2', flags)
        protocol[destination.name] = check_training(destination, args.smoke, detached=bool(index))
        write_json(protocol_path, protocol)

    if protocol['semclean']['batch_trace_sha256'] != protocol['detach']['batch_trace_sha256']:
        raise RuntimeError('Paired training audit traces differ')
    eval_flags = data_args + ['--comparison', 'semclean_detach', '--runs'] + list(map(str, runs))
    eval_flags += ['--seed', str(args.seed)]
    evaluate = out / 'evaluation'
    replay = out / 'evaluation_replay'
    smoke_flags = ['--eval-frames', '8']
    run('tools.experiments.v14.g2.diagnose', eval_flags + ['--out', str(evaluate)]
        + (smoke_flags if args.smoke else []))
    run('tools.experiments.v14.g2.diagnose', eval_flags + ['--out', str(replay)] + smoke_flags)
    expected_epoch = 2 if args.smoke else 60
    for path in (evaluate, replay):
        evaluation = json.loads((path / 'protocol.json').read_text())
        if evaluation['status'] != 'complete' or evaluation['checkpoint_epochs'] != [expected_epoch] * 2:
            raise RuntimeError('Expected completed epoch-{} evaluations: {}'.format(expected_epoch, path))
    for destination in runs:
        if file_sha256(destination / 'last.pth') != protocol[destination.name]['last_sha256']:
            raise RuntimeError('Checkpoint changed during evaluation: {}'.format(destination))
    protocol['eval_replay'] = check_eval_replay(evaluate, replay)
    protocol['far_detection'] = far_summary(evaluate / 'paired_detection.csv')
    if not args.smoke:
        if not protocol['far_detection']['gt']:
            raise RuntimeError('Full validation has no far Car GT')
        a, b = (protocol[dest.name]['moderate_ap'] for dest in runs)
        protocol['attached_minus_detached_moderate_ap'] = {key: a[key] - b[key] for key in a}
    protocol['status'] = 'complete'
    write_json(protocol_path, protocol)
    print('Completed paired experiment: {}'.format(protocol_path))


if __name__ == '__main__':
    main()
