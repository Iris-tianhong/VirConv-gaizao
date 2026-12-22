"""S0-P validation-only geometry preflight with the actual VirConv voxelizer."""

import argparse
import copy
import csv
import json
from pathlib import Path

import numpy as np

from .calibration_g1b import predict
from .export_g1a import digest, frame_seed, save_npz, write_json
from .build_gt_manifest import read_frames
from .ray_expansion_s0 import (ROOT, RANGE_NAMES, load_calibration_class, make_groups,
    select_groups, geometry_diagnostic, add_side_voxels, validate_identity)


class ProjectBaseline:
    """Reference and traced paths both run unmodified DatasetTemplate.

    Tracing inserts source IDs before beta (beta remains last). They are removed
    before the original feature encoder. No project file or global class patched.
    """
    def __init__(self, cfg_file, data_root):
        from easydict import EasyDict
        from pcdet.config import cfg_from_yaml_file
        from pcdet.datasets.dataset import DatasetTemplate
        from pcdet.datasets.kitti.kitti_dataset_mm import KittiDatasetMM
        self.cfg = cfg_from_yaml_file(str(cfg_file), EasyDict())
        cfg = self.cfg.DATA_CONFIG
        if cfg.DATASET != 'KittiDatasetMM' or not cfg.get('LATER_FUSION', True):
            raise ValueError('S0-P currently requires KittiDatasetMM later fusion (VirConv-T)')
        if cfg.POINT_FEATURE_ENCODING.encoding_type != 'absolute_coordinates_encoding_mm' or cfg.POINT_FEATURE_ENCODING.num_features != 8:
            raise ValueError('expected the original 8-feature MM encoder')
        processors = cfg.DATA_PROCESSOR
        if [p.NAME for p in processors] != ['mask_points_and_boxes_outside_range', 'shuffle_points', 'transform_points_to_voxels']:
            raise ValueError('unsupported processor chain; do not silently change baseline')
        if processors[1].SHUFFLE_ENABLED['test']:
            raise ValueError('validation shuffle unsupported by provenance tracing')
        self.dataset = DatasetTemplate(cfg, self.cfg.CLASS_NAMES, training=False, root_path=data_root)
        self.fov_flag = KittiDatasetMM.get_fov_flag
        self.voxel_size = processors[2].VOXEL_SIZE
        self.limits = cfg.POINT_CLOUD_RANGE
        self.max_points = processors[2].MAX_POINTS_PER_VOXEL
        self.baseline_cap = processors[2].MAX_NUMBER_OF_VOXELS['test']
        self.rot_num = self.dataset.rot_num
        self.mm_path = cfg.MM_PATH
        self.fov_only = cfg.FOV_POINTS_ONLY

    def fov_mask(self, raw, calib, image_shape):
        if not self.fov_only:
            return np.ones(len(raw), dtype=bool)
        return self.fov_flag(calib.lidar_to_rect(raw[:, :3]), image_shape, calib)

    def prepare(self, raw, raw_ids, calib, seed, trace=False):
        if len(raw) >= 2**24 or (len(raw_ids) and max(raw_ids) >= 2**24):
            raise ValueError('float32 trace IDs would lose integer precision')
        tagged = np.column_stack([raw[:, :7], raw_ids.astype(np.float32), raw[:, 7]]) if trace else raw.copy()
        captured = {}
        original_forward = self.dataset.point_feature_encoder.forward
        def traced_encoder(data):
            for view in range(self.rot_num):
                suffix = '' if view == 0 else str(view)
                for name in ('points' + suffix, 'points_mm' + suffix):
                    value = data[name]
                    if name.startswith('points_mm'):
                        captured[view] = value.copy()
                    data[name] = np.column_stack([value[:, :7], value[:, 8]])
            return original_forward(data)
        rng_state = np.random.get_state()
        try:
            np.random.seed(seed)
            if trace:
                self.dataset.point_feature_encoder.forward = traced_encoder
            result = self.dataset.prepare_data({'points': tagged, 'mm': np.ones((1, 1)), 'calib': calib})
        finally:
            np.random.set_state(rng_state)
            self.dataset.point_feature_encoder.forward = original_forward
        return result, captured

    def transform(self, groups, view, result):
        transformed = {key: value.copy() for key, value in groups.items()}
        if self.dataset.x_trans is not None:
            flat = transformed['points'].reshape(-1, transformed['points'].shape[-1])
            # Same project functions, same fixed parameters as the reference view.
            data = {'points': flat, 'transform_param': copy.deepcopy(result['transform_param'][view])}
            transformed['points'] = self.dataset.x_trans.forward_with_param(data)['points'].reshape(transformed['points'].shape)
        return transformed


def baseline_block(data, view, mm=True):
    suffix = ('_mm' if mm else '') + ('' if view == 0 else str(view))
    return {'voxels': data['voxels' + suffix], 'coords': data['voxel_coords' + suffix],
            'num_points': data['voxel_num_points' + suffix]}


def frozen_scales(g1b_dir, g1a_dir):
    """Read frozen models; only FIT population is read for the fixed median."""
    card = json.loads((g1b_dir / 'models.json').read_text(encoding='utf-8'))
    split = json.loads((g1b_dir / 'split.json').read_text(encoding='utf-8'))
    protocol = json.loads((g1b_dir / 'protocol.json').read_text(encoding='utf-8'))
    summary = json.loads((g1b_dir / 'summary.json').read_text(encoding='utf-8'))
    if summary['status'] != 'COMPLETE':
        raise ValueError('G1B must be complete')
    if digest(g1a_dir / 'export_config.json') != protocol['export_config_sha256']:
        raise ValueError('G1A export config differs from frozen G1B source')
    config = json.loads((g1a_dir / 'export_config.json').read_text(encoding='utf-8'))
    if config['mode'] != 'independent' or config['smoke_only']:
        raise ValueError('fixed radius requires the full independent G1B fit population')
    selected = [frame for frame in config['frame_ids'] if config['gt_manifest'][frame]['sequence'] in split['fit']]
    models = {'distance_R': card['models']['B2_distance'], 'distance_r68': card['models']['R68_distance']}
    for model in models.values():
        if model.get('bias_curve') or model['center'] != 'original_prediction' or 'lidar_edges_px' in model:
            raise ValueError('S0-P only accepts original-center distance-only frozen models')
    values = []
    for i, frame in enumerate(selected):
        path = g1a_dir / 'virtual_points' / (frame + '.npz')
        if digest(path) != protocol['row_sha256'][frame]:
            raise ValueError('frozen FIT rows checksum failed: ' + frame)
        with np.load(str(path), allow_pickle=False) as rows:
            mask = (rows['population'] == 1) & rows['is_detector_vp'] & rows['valid_gt'] & ~rows['is_input_observed']
            values.append(predict(models['distance_R'], rows['distance'][mask]))
        if (i + 1) % 50 == 0 or i + 1 == len(selected):
            print('fixed-radius FIT-only median {}/{}'.format(i + 1, len(selected)), flush=True)
    radius = np.concatenate(values) if values else np.array([])
    if len(radius) != summary['point_counts']['fit'] or not len(radius):
        raise ValueError('fixed-radius fit population count differs from G1B')
    fixed = float(np.median(radius))
    return models, fixed, {'method': 'exact median of frozen Distance-R scales on G1B FIT Detector-with-GT population',
                          'num_fit_points': len(radius), 'num_fit_frames': len(selected),
                          'models_sha256': digest(g1b_dir / 'models.json'), 'split_sha256': digest(g1b_dir / 'split.json'),
                          'g1b_protocol_sha256': digest(g1b_dir / 'protocol.json')}


def aggregate(rows):
    counts = {key: int(sum(row[key] for row in rows)) for key in rows[0] if key.startswith('num_') or key == 'final_num_voxels'}
    def ratio(a, b):
        return counts[a] / float(counts[b]) if counts[b] else None
    counts.update(frame_views=len(rows), valid_side_ratio=(counts['num_valid_side_minus'] + counts['num_valid_side_plus']) /
                  float(2 * counts['num_source_vp']) if counts['num_source_vp'] else None,
                  overlap_ratio=ratio('num_side_overlap_center_voxels', 'num_raw_side_voxels'),
                  unique_expansion_efficiency=ratio('num_unique_new_side_voxels', 'num_raw_side_voxels'),
                  budget_keep_ratio=ratio('num_budget_kept_side_voxels', 'num_unique_new_side_voxels'),
                  hardware_keep_ratio=ratio('num_hardware_kept_side_voxels', 'num_unique_new_side_voxels'),
                  growth=ratio('num_hardware_kept_side_voxels', 'num_center_voxels'),
                  baseline_cap_hit_rate=float(np.mean([row['center_voxel_cap_hit'] for row in rows])),
                  side_hardware_limited_rate=float(np.mean([row['side_hardware_limited'] for row in rows])),
                  zero_added_voxel_rate=float(np.mean([row['num_hardware_kept_side_voxels'] == 0 for row in rows])))
    counts['side_point_overflow_count'] = int(sum(row['side_point_overflow_count'] for row in rows))
    counts['side_point_overflow_rate'] = counts['side_point_overflow_count'] / float(counts['side_point_overflow_count'] +
        sum(row['num_stored_side_points'] for row in rows)) if sum(row['num_stored_side_points'] + row['side_point_overflow_count'] for row in rows) else None
    return counts


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(args):
    from PIL import Image
    if not 0 <= args.beta <= .5 or args.max_frames < 0 or args.sanity_frames < 1:
        raise ValueError('beta in [0,.5], max-frames>=0 and sanity-frames>=1 required')
    if (not np.isfinite(args.min_camera_depth) or np.isnan(args.max_camera_depth) or
            args.min_camera_depth < 0 or args.max_camera_depth <= args.min_camera_depth):
        raise ValueError('invalid camera depth limits')
    out = args.output_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError('use a fresh output directory; never overwrite frozen S0-P results')
    requested = read_frames(args.frame_list)
    frames = requested[:args.max_frames] if args.max_frames else requested
    # Fail early on unavailable project backend; do not silently use numpy.
    baseline = ProjectBaseline(args.cfg_file, args.detpath.parent)
    models, fixed, provenance = frozen_scales(args.g1b_dir, args.g1a_input_dir)
    hard_max = baseline.baseline_cap if args.hard_max_voxels is None else args.hard_max_voxels
    if hard_max < baseline.baseline_cap:
        raise ValueError('hard max must allow the original baseline voxel cap')
    out.mkdir(parents=True, exist_ok=True)
    (out / 'tests').mkdir(exist_ok=True)
    variants = ('fixed', 'distance_R', 'distance_r68')
    for variant in variants:
        (out / variant).mkdir(exist_ok=True)
    source_files = ['tools/experiments/v10/ray_expansion_s0.py', 'tools/experiments/v10/run_s0_geometry_check.py',
                    'tools/experiments/v10/calibration_g1b.py', 'pcdet/utils/calibration_kitti.py',
                    'pcdet/datasets/dataset.py', 'pcdet/datasets/processor/data_processor.py',
                    'pcdet/datasets/processor/point_feature_encoder.py', 'pcdet/datasets/augmentor/X_transform.py']
    protocol = {'scope': 'all original validation X_TRANS views; MM branch expanded; LiDAR branch unchanged',
                'seed': args.seed, 'cfg_file': str(args.cfg_file.resolve()), 'cfg_sha256': digest(args.cfg_file),
                'base_dataset_cfg_sha256': digest(ROOT / 'tools/cfgs/dataset_configs/kitti_dataset.yaml'),
                'frame_list_sha256': digest(args.frame_list), 'frame_ids': frames,
                'detpath': str(args.detpath.resolve()), 'frozen_scale_provenance': provenance,
                'fixed_radius_camera_z_m': fixed, 'beta': args.beta,
                'baseline_max_voxels': baseline.baseline_cap, 'final_configured_hard_max_voxels': hard_max,
                'max_points_per_voxel': baseline.max_points, 'voxel_size': list(baseline.voxel_size),
                'point_cloud_range': list(baseline.limits), 'num_views': baseline.rot_num,
                'min_camera_depth': args.min_camera_depth,
                'max_camera_depth': args.max_camera_depth if np.isfinite(args.max_camera_depth) else None,
                'scale_input': 'RAW predicted LiDAR Euclidean range; matches G1B; not augmented range or camera-z',
                'uv_source': 'continuous projection of original float16-quantized source xyz via project API; original uv not stored in source npy',
                'bin_owner': 'max source-bin support; lower-bin ties; centers use stored baseline point slots',
                'side_point_order': 'original sampled source order, NEAR then FAR, first max_points per new voxel',
                'capacity_rule': 'floor(beta*unique_center_voxels_per_bin); proportional hard-cap quotas; largest-remainder lower-bin ties; no reallocation of unused candidate quotas',
                'source_cap_policy': 'only groups whose center coordinate is in the actual baseline voxel output may add sides',
                'source_hashes': {name: digest(ROOT / name) for name in source_files},
                'training_augmentation_status': 'NOT_INTEGRATED: shared affine unit tests and project validation X_TRANS only; database/local/pyramid training augmentations require a later gate',
                'network_capacity_status': 'configured preprocessing cap only; no backbone memory/performance claim',
                'floating_point_policy': 'centers unchanged; zero-radius sides snapped to original center to avoid inverse-projection roundoff'}
    protocol['geometry_tolerances'] = {'max_ray_sine': .002, 'max_camera_z_offset_error_m': .002,
                                       'shared_transform_center_atol_m': 1e-5, 'shared_transform_center_rtol': 1e-6}
    write_json(out / 'protocol.json', protocol)
    write_json(out / 'frozen_lookup.json', {'models': models, 'fixed_radius_camera_z_m': fixed, 'provenance': provenance})
    previous_golden = None
    if args.golden_dir:
        previous_golden = json.loads((args.golden_dir / 'golden_manifest.json').read_text(encoding='utf-8'))
        if previous_golden['seed'] != args.seed or previous_golden['cfg_sha256'] != protocol['cfg_sha256'] or previous_golden['frame_id'] not in frames:
            raise ValueError('golden seed/config/frame differs from this run')
    golden = None
    all_rows, range_rows, checks = [], [], []
    diagnostic = {variant: [] for variant in variants}
    input_hashes = {}
    Calibration = load_calibration_class()
    for frame_index, frame in enumerate(frames):
        path = args.detpath / baseline.mm_path / (frame + '.npy')
        calib_path = args.detpath / 'calib' / (frame + '.txt')
        raw = np.load(str(path), allow_pickle=False).astype(np.float32)
        if raw.ndim != 2 or raw.shape[1] != 8 or not np.isfinite(raw).all():
            raise ValueError(frame + ': expected finite Nx8 raw MM points')
        calib = Calibration(str(calib_path))
        with Image.open(str(args.detpath / 'image_2' / (frame + '.png'))) as img:
            shape = (img.height, img.width)
        input_hashes[frame] = {'points_sha256': digest(path), 'calibration_sha256': digest(calib_path), 'image_shape': list(shape)}
        fov = baseline.fov_mask(raw, calib, shape)
        raw_ids = np.flatnonzero(fov)
        visible = raw[fov]
        source_ids = raw_ids[visible[:, -1] == 1]
        source = raw[source_ids]
        local_ids = np.full(len(raw), -1, dtype=np.int64)
        local_ids[source_ids] = np.arange(len(source))
        seed = frame_seed(args.seed, frame)
        reference, _ = baseline.prepare(visible, raw_ids, calib, seed, trace=False)
        traced, captured = baseline.prepare(visible, raw_ids, calib, seed, trace=True)
        radii = {'fixed': np.full(len(source), fixed)}
        distance = np.linalg.norm(source[:, :3], axis=1)
        radii.update({variant: predict(models[variant], distance) for variant in variants[1:]})
        raw_groups = {variant: make_groups(source, calib, radii[variant], source_ids,
                      args.min_camera_depth, args.max_camera_depth) for variant in variants}
        for variant in variants:
            diag = geometry_diagnostic(raw_groups[variant], calib)
            diagnostic[variant].append(diag)
            if (diag.get('ray_sine_max', 0) > .002 or not diag.get('ray_ordered', True) or
                    diag.get('camera_z_offset_error_max_m', 0) > .002):
                raise AssertionError(frame + ': ray geometry failed: ' + str(diag))
        for view in range(baseline.rot_num):
            block = baseline_block(reference, view)
            validate_identity(block, baseline_block(traced, view))
            validate_identity(baseline_block(reference, view, mm=False), baseline_block(traced, view, mm=False))
            sampled = captured[view]
            sampled_ids = sampled[:, 7].astype(np.int64)
            selected = local_ids[sampled_ids]
            if (selected < 0).any():
                raise AssertionError('trace source ID does not refer to an original visible VP')
            for variant in variants:
                group = baseline.transform(select_groups(raw_groups[variant], selected), view, reference)
                expected_center = np.column_stack([sampled[:, :7], sampled[:, 8]])
                np.testing.assert_allclose(group['points'][:, 0], expected_center, atol=1e-5, rtol=1e-6,
                                           err_msg='shared transform / sampling changed original center')
                # Different GEMM batch sizes can change last bits. Always take
                # the actual original pipeline center, never an approximation.
                group['points'][:, 0] = expected_center
                a = group['points'][:, 0, :3].astype(np.float64) - group['points'][:, 1, :3]
                b = group['points'][:, 2, :3].astype(np.float64) - group['points'][:, 0, :3]
                rays = (group['radius_camera_z_m'] > 0) & group['depth_valid'][:, 1:].all(axis=1)
                sine = np.linalg.norm(np.cross(a, b), axis=1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-30)
                transformed_sine = float(sine[rays].max()) if rays.any() else 0.
                if transformed_sine > .002 or (rays.any() and not (np.sum(a[rays] * b[rays], axis=1) > 0).all()):
                    raise AssertionError('transformed group ray direction / ordering failed')
                final, stats, ranges, metadata = add_side_voxels(block, group, baseline.voxel_size, baseline.limits, args.beta, hard_max)
                stats.update(frame_id=frame, view_id=view, model=variant,
                             transformed_ray_sine_max=transformed_sine,
                             center_voxel_cap_hit=bool(len(block['coords']) == baseline.baseline_cap))
                all_rows.append(stats)
                for r in ranges:
                    r.update(frame_id=frame, view_id=view, model=variant)
                    range_rows.append(r)
                if frame_index < args.sanity_frames:
                    no_budget, _, _, _ = add_side_voxels(block, group, baseline.voxel_size, baseline.limits, 0., hard_max)
                    validate_identity(block, no_budget)
                    # Original API generates zero-radius groups before transforms.
                    zero = make_groups(source, calib, np.zeros(len(source)), source_ids)
                    zero = baseline.transform(select_groups(zero, selected), view, reference)
                    zero['points'][:] = expected_center[:, None, :]
                    zero_result, _, _, _ = add_side_voxels(block, zero, baseline.voxel_size, baseline.limits, args.beta, hard_max)
                    validate_identity(block, zero_result)
                    repeated, _, _, repeated_meta = add_side_voxels(block, group, baseline.voxel_size, baseline.limits, args.beta, hard_max)
                    validate_identity(final, repeated)
                    for key in metadata:
                        np.testing.assert_array_equal(metadata[key], repeated_meta[key])
                    checks.append({'frame_id': frame, 'view_id': view, 'model': variant,
                                   'zero_radius': True, 'zero_budget': True, 'determinism': True})
                    count = len(block['coords'])
                    save_npz(out / 'tests' / ('side_metadata_{}_v{}_{}.npz'.format(frame, view, variant)),
                             dict(metadata, coords=final['coords'][count:], num_points=final['num_points'][count:]))
                    sample = {key: value[:1000] for key, value in group.items()}
                    save_npz(out / 'tests' / ('group_sample_{}_v{}_{}.npz'.format(frame, view, variant)), sample)
            if frame_index == 0:
                save_npz(out / 'tests' / ('golden_view_{}.npz'.format(view)), block)
            if previous_golden and frame == previous_golden['frame_id']:
                if input_hashes[frame] != previous_golden['input_hashes']:
                    raise ValueError('golden point/calibration inputs changed')
                with np.load(str(args.golden_dir / ('golden_view_{}.npz'.format(view))), allow_pickle=False) as stored:
                    validate_identity(block, {key: stored[key] for key in block})
        if frame_index == 0:
            golden = {'frame_id': frame, 'seed': args.seed, 'cfg_sha256': protocol['cfg_sha256'],
                      'input_hashes': input_hashes[frame], 'num_views': baseline.rot_num,
                      'source': 'unmodified original DatasetTemplate.prepare_data + actual project voxel backend'}
            write_json(out / 'tests' / 'golden_manifest.json', golden)
        print('[{}/{}] {} center voxel counts {}; invariant passed'.format(frame_index + 1, len(frames), frame,
              [len(baseline_block(reference, v)['coords']) for v in range(baseline.rot_num)]), flush=True)
    write_csv(out / 'per_frame.csv', all_rows)
    write_csv(out / 'per_range.csv', range_rows)
    summaries = {}
    for variant in variants:
        rows = [row for row in all_rows if row['model'] == variant]
        ranges = [row for row in range_rows if row['model'] == variant]
        stats = aggregate(rows)
        stats['range_stats'] = {}
        for name in RANGE_NAMES:
            rr = [row for row in ranges if row['range'] == name]
            totals = {key: int(sum(row[key] for row in rr)) for key in ('center_voxels', 'side_candidates', 'raw_side_voxels',
                       'unique_new_side_voxels', 'side_overlap_center', 'budget', 'budget_kept', 'hardware_kept')}
            totals['growth'] = totals['hardware_kept'] / float(totals['center_voxels']) if totals['center_voxels'] else None
            totals['keep_rate'] = totals['hardware_kept'] / float(totals['unique_new_side_voxels']) if totals['unique_new_side_voxels'] else None
            totals['unique_expansion_efficiency'] = totals['unique_new_side_voxels'] / float(totals['raw_side_voxels']) if totals['raw_side_voxels'] else None
            stats['range_stats'][name] = totals
        stats['geometry'] = {'num_checked': sum(d['num_checked'] for d in diagnostic[variant]),
            'ray_sine_max': max(d.get('ray_sine_max', 0) for d in diagnostic[variant]),
            'transformed_ray_sine_max': max(row['transformed_ray_sine_max'] for row in rows),
            'camera_z_offset_error_max_m': max(d.get('camera_z_offset_error_max_m', 0) for d in diagnostic[variant]),
            'reconstruction_xyz_error_max_m': max(d.get('reconstruction_xyz_error_max_m', 0) for d in diagnostic[variant])}
        summaries[variant] = stats
        write_csv(out / variant / 'per_frame.csv', rows)
        write_csv(out / variant / 'per_range.csv', ranges)
        write_json(out / variant / 'summary.json', stats)
    smoke = len(frames) != len(requested)
    summary = {'status': 'COMPLETE', 'decision': 'SMOKE_ONLY' if smoke else 'REVIEW_REQUIRED',
               'num_frames': len(frames), 'requested_frames': len(requested), 'num_views': baseline.rot_num,
               'baseline_identity': dict(coords_equal=True, voxels_equal=True, num_points_equal=True, features_equal=True),
               'features_definition': 'derived CPU mean of voxel point tensor; no backbone/VFE inference',
               'identity_checked_frame_views': len(frames) * baseline.rot_num,
               'models': summaries, 'fixed_radius_camera_z_m': fixed,
               'gate_scope': 'validation preprocessing and shared-affine simulation; NOT full training augmentation integration',
               'warnings': ['Baseline voxel cap is preserved. Final hard max defaults to baseline cap; full frames may have zero side capacity.',
                            'All source-bin ownership is unique. Actual compute is measured, not matched.',
                            'No detector, AP, training augmentations, hardware VRAM or training GO claim. Review far growth and capacity before proceeding.']}
    write_json(out / 'tests' / 'real_data_invariants.json', {'checks': checks, 'golden_reference_checked': previous_golden is not None,
                                                         'baseline_identity_all_frame_views': True})
    protocol['input_hashes'] = input_hashes
    write_json(out / 'protocol.json', protocol)
    lines = ['# S0-P Geometry & Budget Check', '', 'Decision: ' + summary['decision'], '',
             'Baseline tensor/coordinates/counts preserved in {} frame-views.'.format(summary['identity_checked_frame_views']),
             'Full training augmentation integration is NOT tested. No training or AP evaluation performed.', '',
             '| Model | Raw side voxels | Unique new | Budget kept | Hardware kept | Growth |',
             '|---|---:|---:|---:|---:|---:|']
    for variant, result in summaries.items():
        lines.append('| {} | {} | {} | {} | {} | {:.4f} |'.format(variant, result['num_raw_side_voxels'],
            result['num_unique_new_side_voxels'], result['num_budget_kept_side_voxels'],
            result['num_hardware_kept_side_voxels'], result['growth'] or 0))
    lines += ['', 'Fixed camera-z radius: {:.6g} m (exact G1B FIT median).'.format(fixed),
              'Review each model range_stats for 40-60m / 60m+ growth, keep rate and expansion efficiency.',
              'Center voxel cap-hit rate is a frame/view fraction, not proof that the cap truncated points.',
              'Sources whose center voxel was capped away do not contribute side support.',
              'Center bin support uses retained baseline slots; side bin support counts all valid candidates before point truncation.',
              'Side slots follow original sampled source order, NEAR then FAR; no additional random shuffle.',
              'No extra camera-z maximum is imposed by default; spatial detection limits still apply.', '']
    (out / 'report.md').write_text('\n'.join(lines), encoding='utf-8')
    write_json(out / 'summary.json', summary)
    print('COMPLETE: ' + str(out / 'summary.json'), flush=True)
    return summary


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cfg-file', type=Path, default=ROOT / 'tools/cfgs/models/kitti/VirConv-T.yaml')
    p.add_argument('--detpath', type=Path, required=True, help='KITTI training/ containing MM, calib, image_2')
    p.add_argument('--frame-list', type=Path, required=True, help='Full original validation IDs, not just GT-matched IDs')
    p.add_argument('--g1b-dir', type=Path, required=True)
    p.add_argument('--g1a-input-dir', type=Path, required=True, help='Full original export, used for FIT-only fixed median')
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--seed', type=int, default=1024)
    p.add_argument('--beta', type=float, default=.5)
    p.add_argument('--hard-max-voxels', type=int, help='Defaults to original validation cap; does not change baseline cap')
    p.add_argument('--min-camera-depth', type=float, default=0.)
    p.add_argument('--max-camera-depth', type=float, default=float('inf'))
    p.add_argument('--max-frames', type=int, default=0)
    p.add_argument('--sanity-frames', type=int, default=3)
    p.add_argument('--golden-dir', type=Path, help='Previously generated tests/ directory for baseline regression')
    return p


if __name__ == '__main__':
    run(parser().parse_args())
