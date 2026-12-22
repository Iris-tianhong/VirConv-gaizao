"""S0-P6A: observe the original training pipeline; never generate side points."""

import argparse
import copy
import csv
import hashlib
import json
import pickle
import random
from pathlib import Path

import numpy as np

from .build_gt_manifest import read_frames
from .export_g1a import digest, write_json
from .ray_expansion_s0 import ROOT, RANGE_NAMES, voxel_mapping, coord_keys, range_bin


def capacity_statistics(points, kept_coords, voxel_size, limits, center_max_voxels=16000):
    """Read pre-cap points and native kept coords. 24k is arithmetic only."""
    if not np.isfinite(points).all():
        raise ValueError('nonfinite pre-voxel points')
    coords, inside = voxel_mapping(points, voxel_size, limits)
    raw_coords = np.unique(coords[inside], axis=0) if inside.any() else np.empty((0, 3), dtype=np.int32)
    kept_coords = np.asarray(kept_coords)
    raw_keys = coord_keys(raw_coords, voxel_size, limits)
    kept_keys = coord_keys(kept_coords, voxel_size, limits)
    if len(np.unique(kept_keys)) != len(kept_keys) or not np.isin(kept_keys, raw_keys).all():
        raise ValueError('native kept coordinates are not a unique subset of raw coordinates')
    raw, kept = len(raw_coords), len(kept_coords)
    if kept > center_max_voxels:
        raise ValueError('native output exceeds original center cap')
    target = kept // 2
    row = dict(raw_center_voxels=raw, kept_center_voxels=kept,
               dropped_center_voxels=raw-kept, center_drop_ratio=(raw-kept)/float(raw) if raw else 0.,
               center_cap_hit=int(raw > center_max_voxels), target_side_budget_beta05=target,
               backend_count_differs_from_min=int(kept != min(raw, center_max_voxels)),
               pre_voxel_source_points=len(points), in_range_source_points=int(inside.sum()))
    for cap, label in ((16000, '16k'), (24000, '24k')):
        remaining = cap-kept
        budget = min(target, remaining)
        row['remaining_capacity_'+label] = remaining
        row['realizable_side_'+label] = budget
        row['realizable_growth_'+label] = budget/float(kept) if kept else None
        row['budget_full_fulfillment_'+label] = int(budget == target)
    # A voxel has the same bin before/after truncation: its geometric center.
    def voxel_bins(c):
        xyz = np.asarray(limits[:3], dtype=np.float64) + (c[:, ::-1]+0.5)*np.asarray(voxel_size)
        return np.bincount(range_bin(np.linalg.norm(xyz, axis=1)), minlength=4)
    raw_bins, kept_bins = voxel_bins(raw_coords), voxel_bins(kept_coords)
    point_bins = np.bincount(range_bin(np.linalg.norm(points[inside, :3], axis=1)), minlength=4)
    for i, name in enumerate(RANGE_NAMES):
        row['raw_vox_'+name] = int(raw_bins[i])
        row['kept_vox_'+name] = int(kept_bins[i])
        row['source_points_'+name] = int(point_bins[i])
    return row


class RNG:
    """Read/restore CPU preprocessing RNGs without initializing CUDA."""
    def __init__(self, torch_module=None):
        self.torch = torch_module

    def seed(self, seed):
        random.seed(seed)
        np.random.seed(seed)
        if self.torch is not None:
            self.torch.manual_seed(seed)

    def capture(self):
        return (random.getstate(), np.random.get_state(),
                self.torch.get_rng_state().clone() if self.torch is not None else None)

    def restore(self, state):
        random.setstate(state[0])
        np.random.set_state(state[1])
        if self.torch is not None:
            self.torch.set_rng_state(state[2])

    def hashes(self, state=None):
        state = self.capture() if state is None else state
        return {'python': hashlib.sha256(pickle.dumps(state[0], protocol=4)).hexdigest(),
                'numpy': hashlib.sha256(pickle.dumps(state[1], protocol=4)).hexdigest(),
                'torch_cpu': hashlib.sha256(state[2].numpy().tobytes()).hexdigest() if state[2] is not None else None}


def array_signature(value):
    value = np.asarray(value)
    return (str(value.dtype), value.shape, hashlib.sha256(value.tobytes(order='C')).hexdigest())


def point_signatures(data):
    return {key: array_signature(value) for key, value in data.items()
            if key.startswith('points') and isinstance(value, np.ndarray)}


def sampler_signature(augmentors):
    state = [(type(a).__name__, getattr(a, 'sample_groups', None),
              getattr(a, 'sample_class_num', None)) for a in augmentors]
    return hashlib.sha256(pickle.dumps(state, protocol=4)).hexdigest()


class Observer:
    """Instance-only read hooks; the reference has capacity statistics disabled.

    Each original callable is invoked once with the original arguments and data.
    Both independently constructed samplers advance across the same frame order.
    """
    def __init__(self, dataset, rng, voxel_size, limits, statistics):
        self.dataset, self.rng = dataset, rng
        self.voxel_size, self.limits, self.statistics = voxel_size, limits, statistics
        self.augmentors = list(dataset.data_augmentor.data_augmentor_queue)
        self.reset()
        dataset.data_augmentor.data_augmentor_queue = [
            self.wrap(a, 'augment/'+str(i)+'/'+self.name(a), points=i == len(self.augmentors)-1)
            for i, a in enumerate(self.augmentors)]
        dataset.input_point_discard = self.wrap(dataset.input_point_discard, 'vp_discard')
        dataset.point_feature_encoder.forward = self.wrap(dataset.point_feature_encoder.forward, 'encoder', points=True)
        dataset.data_processor.data_processor_queue = [
            self.wrap(p, 'processor/'+str(i)+'/'+self.name(p), points=self.name(p) == 'transform_points_to_voxels',
                      voxel=self.name(p) == 'transform_points_to_voxels')
            for i, p in enumerate(dataset.data_processor.data_processor_queue)]

    @staticmethod
    def name(call):
        base = getattr(call, 'func', call)
        return getattr(base, '__name__', type(base).__name__)

    def reset(self):
        self.stages, self.rows = [], []

    def wrap(self, original, name, points=False, voxel=False):
        def observed(*args, **kwargs):
            data = kwargs.get('data_dict', args[0] if args else None)
            entry = {'stage': name, 'before_rng': self.rng.hashes()}
            if points:
                entry['before_points'] = point_signatures(data)
            # Copy only in the statistics path; never insert features or IDs.
            pre_voxel = data['points_mm'].copy() if voxel and self.statistics else None
            result = original(*args, **kwargs)
            entry['after_rng'] = self.rng.hashes()
            if points:
                entry['after_points'] = point_signatures(result)
            self.stages.append(entry)
            if voxel and self.statistics:
                row = capacity_statistics(pre_voxel, result['voxel_coords_mm'], self.voxel_size, self.limits)
                row.update(frame_id=str(result['frame_id']), view_id=0)
                self.rows.append(row)
            return result
        return observed


def assert_output_identity(reference, observed):
    if set(reference) != set(observed):
        raise AssertionError('dataset output keys differ')
    checked = []
    for key, value in reference.items():
        other = observed[key]
        if isinstance(value, np.ndarray):
            if array_signature(value) != array_signature(other):
                raise AssertionError('dataset output differs: '+key)
            checked.append(key)
        elif isinstance(value, (str, int, float, bool)):
            if value != other:
                raise AssertionError('dataset output differs: '+key)
    required = {'points', 'points_mm', 'voxels', 'voxels_mm', 'voxel_coords',
                'voxel_coords_mm', 'voxel_num_points', 'voxel_num_points_mm', 'gt_boxes'}
    if not required.issubset(checked):
        raise AssertionError('missing expected original training output: '+str(required-set(checked)))
    return checked


def compare_frame(reference, statistics, index, rng):
    reference.reset()
    statistics.reset()
    start = rng.capture()
    original = reference.dataset[index]
    end_original = rng.capture()
    rng.restore(start)
    observed = statistics.dataset[index]
    if rng.hashes(end_original) != rng.hashes():
        raise AssertionError('final RNG states differ')
    if reference.stages != statistics.stages:
        raise AssertionError('stage RNG or point/feature/order hashes differ')
    if sampler_signature(reference.augmentors) != sampler_signature(statistics.augmentors):
        raise AssertionError('database sampler mutable states differ')
    checked = assert_output_identity(original, observed)
    if not statistics.rows or statistics.rows[-1]['frame_id'] != str(observed['frame_id']):
        raise AssertionError('capacity observation does not match returned frame')
    row = statistics.rows[-1].copy()
    row['preprocessing_attempts'] = len(statistics.rows)
    return row, {'matched': True, 'output_arrays_checked': checked,
                 'stages': statistics.stages, 'end_rng': rng.hashes(),
                 'sampler_state_sha256': sampler_signature(statistics.augmentors)}


def describe(values):
    values = np.asarray(values, dtype=np.float64)
    if not len(values):
        return None
    result = {'mean': float(values.mean()), 'max': float(values.max())}
    result.update({'p'+str(p): float(np.percentile(values, p)) for p in (10, 25, 50, 75, 90, 95)})
    return result


def summarize(rows):
    summary = {'frame_views': len(rows), 'empty_center_frame_views': sum(r['kept_center_voxels'] == 0 for r in rows),
               'interpretation': 'Capacity upper bounds only; no side points, AP, latency or VRAM measured.',
               'range_definition': 'Post-augmentation Euclidean LiDAR range; voxels use geometric centers.',
               'identity_passed_frame_views': len(rows),
               'resampled_requests': sum(r['preprocessing_attempts'] > 1 for r in rows),
               'unique_returned_frames': len(set(r['frame_id'] for r in rows)),
               'backend_count_differs_from_min': sum(r['backend_count_differs_from_min'] for r in rows)}
    for key in ('raw_center_voxels', 'kept_center_voxels', 'dropped_center_voxels',
                'center_drop_ratio', 'remaining_capacity_16k', 'remaining_capacity_24k',
                'realizable_growth_16k', 'realizable_growth_24k'):
        summary[key] = describe([r[key] for r in rows if r[key] is not None])
    summary['center_cap_hit_rate'] = sum(r['center_cap_hit'] for r in rows)/float(len(rows))
    total_raw = sum(r['raw_center_voxels'] for r in rows)
    summary['pooled_center_drop_ratio'] = sum(r['dropped_center_voxels'] for r in rows)/float(total_raw) if total_raw else None
    for label in ('16k', '24k'):
        summary['zero_remaining_capacity_rate_'+label] = sum(r['remaining_capacity_'+label] == 0 for r in rows)/float(len(rows))
        valid = [r for r in rows if r['kept_center_voxels'] > 0]
        summary['growth_rate_denominator_'+label] = len(valid)
        for name, predicate in [('ge_025', lambda g: g >= .25), ('ge_04', lambda g: g >= .4),
                                ('eq_05', lambda g: g == .5), ('zero', lambda g: g == 0.)]:
            summary['growth_'+name+'_rate_'+label] = sum(predicate(r['realizable_growth_'+label]) for r in valid)/float(len(valid)) if valid else None
        summary['budget_full_fulfillment_rate_'+label] = sum(r['budget_full_fulfillment_'+label] for r in valid)/float(len(valid)) if valid else None
    return summary


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_results(output, rows, protocol):
    summary = summarize(rows)
    summary['protocol'] = protocol
    write_json(output/'summary.json', summary)
    write_csv(output/'per_frame_view.csv', rows)
    ranges = []
    for name in RANGE_NAMES:
        raw = sum(r['raw_vox_'+name] for r in rows)
        kept = sum(r['kept_vox_'+name] for r in rows)
        ranges.append(dict(range_bin=name, raw_voxels=raw, kept_voxels=kept, dropped_voxels=raw-kept,
                           retention=kept/float(raw) if raw else None,
                           in_range_source_points=sum(r['source_points_'+name] for r in rows)))
    write_csv(output/'per_range.csv', ranges)
    lines = ['# S0-P6A original training capacity audit', '',
             'All requested samples passed paired point, feature, order, voxel tensor and RNG checks.',
             'Center cap stays 16000. 16000/24000 final caps are arithmetic simulations only.',
             'This is one seeded traversal of training preprocessing, not detector training or all epochs.',
             'Empty centers are excluded from growth rates; odd center counts have floor-rounded budgets.',
             '24k budget fulfillment follows algebraically from center <=16k; it does not prove real side retention.', '',
             '| Statistic | Value |', '|---|---:|']
    for key, value in summary.items():
        if isinstance(value, dict) and key != 'protocol':
            for statistic, number in value.items():
                lines.append('| {} {} | {:.6g} |'.format(key, statistic, number))
        elif isinstance(value, (int, float)):
            lines.append('| {} | {:.6g} |'.format(key, value))
    lines += ['', 'Range retention is a secondary diagnostic using fixed geometric voxel-center bins.',
              'Engineering thresholds 0.20/0.30 are screening heuristics, not scientific sufficiency criteria.',
              'No research GO/NO-GO is assigned automatically.']
    (output/'report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    return summary


def load_project(cfg_file, data_root):
    # Import before seeding/paired construction (including extension imports).
    import torch
    from easydict import EasyDict
    from pcdet.config import cfg_from_yaml_file
    from pcdet.datasets.kitti.kitti_dataset_mm import KittiDatasetMM
    from pcdet.utils.common_utils import create_logger
    cfg = cfg_from_yaml_file(str(cfg_file), EasyDict())
    dc = cfg.DATA_CONFIG
    if dc.DATASET != 'KittiDatasetMM' or not dc.get('LATER_FUSION', True):
        raise ValueError('requires original KittiDatasetMM later-fusion VirConv-T')
    if dc.DATA_SPLIT['train'] != 'train':
        raise ValueError('requires original train split')
    if dc.POINT_FEATURE_ENCODING.encoding_type != 'absolute_coordinates_encoding_mm' or dc.POINT_FEATURE_ENCODING.num_features != 8:
        raise ValueError('requires original 8-feature MM encoder')
    processors = dc.DATA_PROCESSOR
    if [p.NAME for p in processors] != ['mask_points_and_boxes_outside_range', 'shuffle_points', 'transform_points_to_voxels']:
        raise ValueError('unsupported processor chain')
    if processors[-1].MAX_NUMBER_OF_VOXELS['train'] != 16000:
        raise ValueError('original training center cap must be 16000; config will not be changed')
    logger = create_logger()
    def factory():
        return KittiDatasetMM(copy.deepcopy(dc), cfg.CLASS_NAMES, training=True, root_path=data_root, logger=logger)
    return cfg, factory, RNG(torch)


def run(args):
    frames = read_frames(args.frame_list)
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError('use a fresh output directory; existing results will not be overwritten')
    cfg, factory, rng = load_project(args.cfg_file, args.data_root)
    rng.seed(args.seed)
    initial = rng.capture()
    reference = factory()
    post_reference = rng.capture()
    rng.restore(initial)
    statistics = factory()
    if rng.hashes(post_reference) != rng.hashes():
        raise AssertionError('dataset constructors consumed different RNG states')
    for dataset in (reference, statistics):
        if not dataset.training or dataset.rot_num != 1:
            raise ValueError('original training dataset must have exactly one view')
        if dataset.sample_id_list != frames:
            raise ValueError('frame list must exactly match original ImageSets/train.txt')
    ids = [str(info['point_cloud']['lidar_idx']) for info in reference.kitti_infos]
    other_ids = [str(info['point_cloud']['lidar_idx']) for info in statistics.kitti_infos]
    if len(ids) != len(set(ids)) or set(ids) != set(frames) or ids != other_ids:
        raise ValueError('training infos must contain exactly the original train frames, without duplicates')
    index_by_frame = {frame: i for i, frame in enumerate(ids)}
    processor = cfg.DATA_CONFIG.DATA_PROCESSOR[-1]
    a = Observer(reference, rng, processor.VOXEL_SIZE, cfg.DATA_CONFIG.POINT_CLOUD_RANGE, False)
    b = Observer(statistics, rng, processor.VOXEL_SIZE, cfg.DATA_CONFIG.POINT_CLOUD_RANGE, True)
    if sampler_signature(a.augmentors) != sampler_signature(b.augmentors):
        raise AssertionError('initial sampler states differ')
    # Local RNG leaves original preprocessing RNG untouched; smoke is full prefix.
    order = [frames[i] for i in np.random.RandomState(args.seed).permutation(len(frames))]
    if args.max_frames:
        order = order[:args.max_frames]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    sources = [args.cfg_file, args.frame_list, ROOT/'tools/cfgs/dataset_configs/kitti_dataset.yaml',
               Path(__file__), ROOT/'tools/experiments/v10/ray_expansion_s0.py',
               ROOT/'pcdet/datasets/dataset.py', ROOT/'pcdet/datasets/kitti/kitti_dataset_mm.py',
               ROOT/'pcdet/datasets/processor/data_processor.py', ROOT/'pcdet/datasets/processor/point_feature_encoder.py',
               ROOT/'pcdet/datasets/augmentor/data_augmentor.py', ROOT/'pcdet/datasets/augmentor/database_sampler.py',
               ROOT/'pcdet/datasets/augmentor/augmentor_utils.py']
    sources += [args.data_root/p for p in cfg.DATA_CONFIG.INFO_PATH['train']]
    for augment in cfg.DATA_CONFIG.DATA_AUGMENTOR.AUG_CONFIG_LIST:
        sources += [args.data_root/p for p in augment.get('DB_INFO_PATH', [])]
    protocol = {'stage': 'S0-P6A', 'seed': args.seed, 'training': True, 'rot_num': 1,
                'center_max_voxels': 16000, 'simulated_final_max_voxels': [16000, 24000], 'beta': .5,
                'data_root': str(args.data_root), 'original_config': json.loads(json.dumps(cfg, default=str)),
                'requested_frames': order, 'source_sha256': {str(p): digest(p) for p in sources},
                'rng_scope': ['python', 'numpy', 'torch_cpu'], 'identity_check': 'every requested frame',
                'sampling': 'local seeded permutation; smoke is full traversal prefix; native empty-GT resampling preserved',
                'execution': 'single-process original __getitem__; no DataLoader, batches, model or optimization',
                'range_definition': 'valid pre-voxel points: Euclidean range; voxels: geometric center range'}
    write_json(args.output_dir/'protocol.json', protocol)
    rows = []
    with (args.output_dir/'rng_stage_checks.jsonl').open('w', encoding='utf-8') as log:
        for position, frame in enumerate(order):
            row, check = compare_frame(a, b, index_by_frame[frame], rng)
            row['requested_frame_id'] = frame
            rows.append(row)
            if position == 0:
                generator = statistics.data_processor.voxel_generator
                protocol['voxel_backend'] = {'wrapper': type(generator).__name__,
                                             'spconv_version_branch': generator.spconv_ver,
                                             'generator': type(generator._voxel_generator).__name__}
                protocol['runtime'] = {'numpy': np.__version__, 'torch': getattr(rng.torch, '__version__', None)}
                write_json(args.output_dir/'protocol.json', protocol)
            check.update(requested_frame_id=frame, returned_frame_id=row['frame_id'])
            if position < args.rng_log_frames:
                log.write(json.dumps(check, sort_keys=True)+'\n')
                log.flush()
            if (position+1) % 10 == 0 or position+1 == len(order):
                print('[{}/{}] {} raw={} kept={} g16={}'.format(position+1, len(order), frame,
                      row['raw_center_voxels'], row['kept_center_voxels'], row['realizable_growth_16k']), flush=True)
    summary = write_results(args.output_dir, rows, protocol)
    print('Identity checks passed: {}; cap-hit rate: {:.4f}'.format(len(rows), summary['center_cap_hit_rate']))


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument('--cfg-file', type=Path, default=ROOT/'tools/cfgs/models/kitti/VirConv-T.yaml')
    result.add_argument('--data-root', type=Path, required=True)
    result.add_argument('--frame-list', type=Path, required=True)
    result.add_argument('--output-dir', type=Path, required=True)
    result.add_argument('--seed', type=int, default=1024)
    result.add_argument('--max-frames', type=int, default=0, help='0: full train; 128: smoke')
    result.add_argument('--rng-log-frames', type=int, default=128, help='checks still run on every frame')
    return result


if __name__ == '__main__':
    arguments = parser().parse_args()
    if arguments.max_frames < 0 or arguments.rng_log_frames < 0:
        raise ValueError('frame limits must be nonnegative')
    run(arguments)
