"""Train/evaluate/validate P3A without modifying original VirConv registries."""

import argparse
import json
import sys
from pathlib import Path


def _deep_merge(base, override):
    result = dict(base)
    for key, value in override.items():
        if key == '_BASE_CONFIG_':
            continue
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def _yaml_load(stream, yaml_module):
    loader = getattr(yaml_module, 'FullLoader', None)
    if loader is not None:
        return yaml_module.load(stream, Loader=loader)
    return yaml_module.load(stream)


def _resolve_config_tree(node, source_path, yaml_module):
    """Resolve `_BASE_CONFIG_` at every mapping depth."""
    if not isinstance(node, dict):
        return node
    resolved = {}
    base_name = node.get('_BASE_CONFIG_')
    if base_name is not None:
        base_path = Path(base_name)
        if not base_path.is_absolute() and not base_path.is_file():
            base_path = source_path.parent / base_path
        base_path = base_path.resolve()
        with base_path.open('r', encoding='utf-8') as stream:
            base_node = _yaml_load(stream, yaml_module)
        resolved = _resolve_config_tree(base_node, base_path, yaml_module)
    override = {
        key: _resolve_config_tree(value, source_path, yaml_module)
        for key, value in node.items() if key != '_BASE_CONFIG_'
    }
    return _deep_merge(resolved, override)


def _register():
    from .road_relative_dataset_p3a import register_dataset
    register_dataset()


def _install_recursive_config_loader():
    """Expand nested ``_BASE_CONFIG_`` entries for the new compact configs.

    VirConv-T.yaml itself inherits the KITTI dataset yaml.  The repository's
    stock loader expands only one level when a whole model yaml is used as a
    base, so this process-local loader resolves all levels before tools.train
    or tools.test imports ``cfg_from_yaml_file``.
    """
    import yaml
    from easydict import EasyDict
    import pcdet.config as config_module

    def load(path):
        path = Path(path).resolve()
        with path.open('r', encoding='utf-8') as stream:
            current = _yaml_load(stream, yaml)
        return _resolve_config_tree(current, path, yaml)

    def recursive_cfg_from_yaml_file(cfg_file, config):
        config.update(EasyDict(load(Path(cfg_file))))
        return config

    config_module.cfg_from_yaml_file = recursive_cfg_from_yaml_file


def _validate(arguments):
    parser = argparse.ArgumentParser(description='Validate one P3A data sample')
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
    suffixes = [''] if args.training else [('', '1', '2')[i] for i in range(dataset.rot_num)]
    streams = {}
    for suffix in suffixes:
        streams[suffix or 'base'] = {
            'lidar_voxel_width': int(sample['voxels' + suffix].shape[-1]),
            'virtual_voxel_width': int(sample['voxels_mm' + suffix].shape[-1]),
            'road_diagnostics': sample['road_diagnostics' + suffix].tolist(),
        }
    result = {
        'status': 'ready', 'dataset': type(dataset).__name__,
        'mode': str(cfg.DATA_CONFIG.ROAD_RELATIVE_P3A.MODE),
        'num_point_features': int(dataset.point_feature_encoder.num_point_features),
        'frame_id': str(sample['frame_id']), 'streams': streams,
    }
    if any(item['lidar_voxel_width'] != 13 or item['virtual_voxel_width'] != 13
           for item in streams.values()):
        raise RuntimeError('P3A validation expected 13-channel voxels')
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ('train', 'test', 'validate'):
        raise SystemExit(
            'usage: python -m tools.experiments.v8.run_road_relative_feature_p3a '
            '{train,test,validate} [original arguments]')
    action = sys.argv[1]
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
        print('[P3A] experiment_seed=%d' % experiment_seed, flush=True)
        from tools.train import main as original_main
    else:
        from tools.test import main as original_main
    original_main()


if __name__ == '__main__':
    main()
