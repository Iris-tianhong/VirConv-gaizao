"""Train/evaluate/validate frozen VirConv-T + VP-only road modulation."""

import argparse
import json
import sys

import numpy as np
import torch

from .road_modulation_p3b import ZeroInitRoadModulation
from .run_road_relative_feature_p3a import _install_recursive_config_loader


def _register():
    from .road_modulation_dataset_p3b import register_dataset
    from .road_modulation_model_p3b import install_model_builder
    register_dataset()
    install_model_builder()


def _validate(arguments):
    parser = argparse.ArgumentParser(description='Validate one P3B sample')
    parser.add_argument('--cfg_file', required=True)
    parser.add_argument('--sample_index', type=int, default=0)
    parser.add_argument('--training', action='store_true')
    args = parser.parse_args(arguments)
    from pcdet.config import cfg, cfg_from_yaml_file
    from pcdet.datasets import build_dataloader
    cfg_from_yaml_file(args.cfg_file, cfg)
    dataset, _, _ = build_dataloader(
        dataset_cfg=cfg.DATA_CONFIG, class_names=cfg.CLASS_NAMES,
        batch_size=1, dist=False, workers=0, training=args.training)
    sample = dataset[args.sample_index]
    suffixes = [''] if args.training else [
        ('', '1', '2')[i] for i in range(dataset.rot_num)]
    streams = {}
    for suffix in suffixes:
        lidar = sample['voxels' + suffix]
        virtual = sample['voxels_mm' + suffix]
        streams[suffix or 'base'] = {
            'lidar_voxel_width': int(lidar.shape[-1]),
            'virtual_voxel_width': int(virtual.shape[-1]),
            'road_diagnostics': sample[
                'road_diagnostics' + suffix].tolist(),
            'lidar_road_abs_max': float(np.abs(lidar[..., 8:12]).max()),
            'vp_road_abs_sum': float(np.abs(virtual[..., 8:12]).sum()),
        }
    adapter = ZeroInitRoadModulation(feature_dim=8, hidden_dim=16)
    base = torch.randn(32, 8)
    prior = torch.randn(32, 4)
    exact_identity = bool(torch.equal(adapter(base, prior), base))
    result = {
        'status': 'ready',
        'frame_id': str(sample['frame_id']),
        'dataset': type(dataset).__name__,
        'model_visible_feature_dim': int(
            dataset.point_feature_encoder.num_point_features),
        'zero_init_exact_identity': exact_identity,
        'streams': streams,
    }
    if not exact_identity:
        raise RuntimeError('zero-init adapter is not an exact identity')
    if any(item['lidar_voxel_width'] != 12
           or item['virtual_voxel_width'] != 12
           or item['lidar_road_abs_max'] != 0.0
           for item in streams.values()):
        raise RuntimeError('P3B stream validation failed')
    print(json.dumps(result, ensure_ascii=False, indent=2))


def _has_option(name):
    return name in sys.argv[2:]


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ('train', 'test', 'validate'):
        raise SystemExit(
            'usage: python -m tools.experiments.v8.run_road_modulation_p3b '
            '{train,test,validate} [arguments]')
    action = sys.argv[1]
    if action == 'train' and not (
            _has_option('--pretrained_model') or _has_option('--ckpt')):
        raise SystemExit(
            'P3B training requires --pretrained_model <B0 checkpoint>; '
            'use --ckpt only to resume an existing P3B run')
    experiment_seed = 1024
    if '--experiment_seed' in sys.argv:
        position = sys.argv.index('--experiment_seed')
        try:
            experiment_seed = int(sys.argv[position + 1])
        except (IndexError, ValueError):
            raise SystemExit('--experiment_seed requires one integer')
        del sys.argv[position:position + 2]
    _install_recursive_config_loader()
    _register()
    if action == 'validate':
        _validate(sys.argv[2:])
        return
    sys.argv = [sys.argv[0]] + sys.argv[2:]
    if action == 'train':
        from pcdet.utils import common_utils
        original_set_random_seed = common_utils.set_random_seed

        def set_experiment_seed(_ignored_stock_seed):
            return original_set_random_seed(experiment_seed)

        common_utils.set_random_seed = set_experiment_seed
        print('[P3B] experiment_seed=%d' % experiment_seed, flush=True)
        from tools.train import main as original_main
    else:
        from tools.test import main as original_main
    original_main()


if __name__ == '__main__':
    main()

