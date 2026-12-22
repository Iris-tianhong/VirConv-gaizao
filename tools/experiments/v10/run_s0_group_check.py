"""P6B: native training group replay and actual side-support audit, no detector."""

import argparse
import json
from pathlib import Path

import numpy as np

from .build_gt_manifest import read_frames
from .export_g1a import digest, write_json, save_npz
from .group_trace_s0 import (Registry, COVERAGE, VARIANTS, install_group_trace,
                             install_reference_records)
from .ray_expansion_s0 import (ROOT, RANGE_NAMES, add_side_voxels, validate_identity,
                                voxel_mapping, coord_keys, range_bin, mean_features)
from .run_s0_geometry_check import baseline_block
from .run_s0_train_capacity import (load_project, assert_output_identity, sampler_signature,
                                    describe, write_csv)


def load_lookup(path):
    lookup = json.loads(path.read_text(encoding='utf-8'))
    fixed = lookup['fixed_radius_camera_z_m']
    if abs(fixed-.8901527591024749) > 1e-9:
        raise ValueError('fixed radius differs from frozen S0-P FIT median')
    for name, identifier in [('distance_R', 'B2_distance'), ('distance_r68', 'R68_distance')]:
        model = lookup['models'][name]
        if model['id'] != identifier or model['center'] != 'original_prediction' or model.get('bias_curve') or 'lidar_edges_px' in model:
            raise ValueError('requires frozen distance-only original-center models')
    return lookup


def actual_position_ranges(baseline, group, result, size, limits):
    center_coords, inside = voxel_mapping(group['points'][:, 0], size, limits)
    base_keys = coord_keys(baseline['coords'], size, limits)
    eligible = inside & np.in1d(coord_keys(center_coords, size, limits), base_keys)
    side = group['points'][:, 1:].reshape(-1, 8)
    coords, side_inside = voxel_mapping(side, size, limits)
    valid = side_inside & group['depth_valid'][:, 1:].reshape(-1) & np.repeat(eligible, 2)
    candidate = np.unique(coords[valid], axis=0) if valid.any() else np.empty((0, 3), np.int32)
    new = candidate[~np.in1d(coord_keys(candidate, size, limits), base_keys)]
    def bins(c):
        xyz = np.asarray(limits[:3])+(c[:, ::-1]+.5)*np.asarray(size)
        return np.bincount(range_bin(np.linalg.norm(xyz, axis=1)), minlength=4)
    centers, candidates = bins(baseline['coords']), bins(new)
    kept = bins(result['coords'][len(base_keys):])
    return [dict(range=name, center_voxels=int(centers[b]), unique_new_side_voxels=int(candidates[b]),
                 hardware_kept=int(kept[b]), growth=int(kept[b])/float(centers[b]) if centers[b] else None)
            for b, name in enumerate(RANGE_NAMES)]


def expand_variants(data, capture, registry, size, limits):
    base = baseline_block(data, 0)
    points, tags = capture['points'], capture['tags']
    outputs, rows, source_rows, position_rows, samples = {}, [], [], [], {}
    # Disabled is the already checked native dataset output, with no appended voxels.
    identities = {'disabled': True}
    for variant in VARIANTS:
        groups = registry.groups(points, tags, variant)
        if variant == 'zero_radius':
            zero, _, _, _ = add_side_voxels(base, groups, size, limits, beta=.5, hard_max=24000)
            validate_identity(base, zero)
            identities['zero_radius'] = True
            continue
        beta_zero, _, _, _ = add_side_voxels(base, groups, size, limits, beta=0., hard_max=24000)
        validate_identity(base, beta_zero)
        identities['beta_zero_'+variant] = True
        result, stats, source, metadata = add_side_voxels(base, groups, size, limits, beta=.5, hard_max=24000)
        n = len(base['coords'])
        validate_identity(base, {k: v[:n] for k, v in result.items()})
        identities['normal_center_'+variant] = True
        value = dict(data)
        for target, key in [('voxels_mm', 'voxels'), ('voxel_coords_mm', 'coords'), ('voxel_num_points_mm', 'num_points')]:
            value[target] = result[key]
        outputs[variant] = value
        target_budget = sum(r['budget'] for r in source)
        rows.append(dict(stats, frame_id=capture['frame_id'], view_id=0, model=variant,
                         target_side_budget=target_budget,
                         global_floor_budget=n//2, per_bin_floor_loss=n//2-target_budget,
                         budget_fulfillment=stats['num_hardware_kept_side_voxels']/float(target_budget) if target_budget else None,
                         final_cap_hit=int(stats['final_num_voxels'] >= 24000), center_identity=True,
                         group_consistency_violations=0))
        for r in source:
            source_rows.append(dict(r, frame_id=capture['frame_id'], view_id=0, model=variant, range_definition='source_sensor'))
        for r in actual_position_ranges(base, groups, result, size, limits):
            position_rows.append(dict(r, frame_id=capture['frame_id'], view_id=0, model=variant, range_definition='augmented_voxel_center'))
        # Small lineage sample, not full intermediate point clouds.
        sample = np.linspace(0, len(points)-1, min(1000, len(points))).astype(int) if len(points) else np.array([], int)
        samples[variant] = {'points': groups['points'][sample], 'depth_valid': groups['depth_valid'][sample],
                            'trace_id': tags[sample], 'source_lineage_id': registry.lineage[tags[sample]],
                            'source_range_m': registry.source_range[tags[sample]],
                            'augmented_range_m': np.linalg.norm(points[sample, :3], axis=1),
                            'kept_side_coords_sample': result['coords'][n:n+1000],
                            'kept_side_trace_ids_sample': metadata['source_vp_id'][:1000],
                            'kept_side_source_bins_sample': metadata['source_distance_bin'][:1000]}
    return outputs, rows, source_rows, position_rows, identities, samples


def check_batch(dataset, originals, variants):
    """Use the real collator, preserving every center voxel within each sample."""
    original = dataset.collate_batch(originals)
    checks = {}
    for variant in VARIANTS[:3]:
        batch = dataset.collate_batch([v[variant] for v in variants])
        for modality in ('', '_mm'):
            start_a = start_b = 0
            for a, b in zip(originals, [v[variant] for v in variants]):
                na, nb = len(a['voxel_coords'+modality]), len(b['voxel_coords'+modality])
                for key in ('voxel_coords', 'voxels', 'voxel_num_points'):
                    np.testing.assert_array_equal(original[key+modality][start_a:start_a+na],
                                                  batch[key+modality][start_b:start_b+na])
                start_a += na
                start_b += nb
        features = mean_features(batch['voxels_mm'], batch['voxel_num_points_mm'])
        if not np.isfinite(features).all() or batch['batch_size'] != len(originals):
            raise AssertionError('nonfinite features or wrong original collated batch size')
        checks[variant] = {'batch_size': len(originals), 'mm_voxels': len(batch['voxels_mm']), 'center_identity': True}
    return checks


def aggregate(rows, sources, positions, coverage, directed):
    models = {}
    for variant in VARIANTS[:3]:
        selected = [r for r in rows if r['model'] == variant]
        totals = {key: sum(r[key] for r in selected) for key in selected[0] if key.startswith('num_')}
        def ratio(a, b):
            return totals[a]/float(totals[b]) if totals[b] else None
        models[variant] = dict(counts=totals,
            growth=describe([r['growth'] for r in selected if r['growth'] is not None]),
            final_voxels=describe([r['final_num_voxels'] for r in selected]),
            valid_side_rate=totals['num_valid_side_minus']+totals['num_valid_side_plus'],
            unique_new_voxel_rate=ratio('num_unique_new_side_voxels', 'num_raw_side_voxels'),
            budget_fulfillment=sum(r['num_hardware_kept_side_voxels'] for r in selected)/float(sum(r['target_side_budget'] for r in selected)) if sum(r['target_side_budget'] for r in selected) else None,
            final_cap_hit_rate=sum(r['final_cap_hit'] for r in selected)/float(len(selected)),
            hardware_limited_frames=sum(r['side_hardware_limited'] for r in selected))
        models[variant]['valid_side_rate'] = (models[variant]['valid_side_rate']/float(2*totals['num_source_vp'])
                                              if totals['num_source_vp'] else None)
        eligible = totals['num_center_points']-totals['num_center_cap_excluded_groups']
        models[variant]['eligible_source_groups'] = eligible
        models[variant]['eligible_conditioned_valid_side_rate'] = (
            (totals['num_valid_side_minus']+totals['num_valid_side_plus'])/float(2*eligible)
            if eligible else None)
        for label, records in [('source', sources), ('augmented_position', positions)]:
            table = []
            for name in RANGE_NAMES:
                selected_range = [r for r in records if r['model'] == variant and r['range'] == name]
                center = sum(r['center_voxels'] for r in selected_range)
                kept = sum(r['hardware_kept'] for r in selected_range)
                table.append(dict(range=name, center_voxels=center, kept_side_voxels=kept,
                                  growth=kept/float(center) if center else None))
            models[variant][label+'_ranges'] = table
    missing = [key for key in COVERAGE if not coverage[key] and not directed.get(key, {}).get('passed', False)]
    far = all(sum(r['kept_side_voxels'] for r in models[v][label+'_ranges'][2:]) > 0
              for v in ('distance_R', 'distance_r68') for label in ('source', 'augmented_position'))
    limited = any(models[v]['hardware_limited_frames'] for v in VARIANTS[:3])
    status = 'GO' if not missing and far and not limited else 'REVIEW_REQUIRED'
    return dict(stage='S0-P6B', status=status, frames=len(rows)//3, frame_view_models=len(rows),
                center_identity_all_passed=True, group_consistency_violations=0,
                operator_coverage=coverage, unverified_operators=missing, directed_operator_checks=directed,
                range40plus_support_present=far, models=models,
                gate_note='Positive 40m+ support is a presence check; inspect counts/growth for material support. No AP or runtime claim.')


def run(args):
    frames = read_frames(args.frame_list)
    if args.max_frames < 1 or args.max_frames > 128:
        raise ValueError('P6B first stage is limited to 1..128 frames')
    if args.seed != 1024:
        raise ValueError('the frozen first P6B stage requires seed=1024')
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError('use a fresh output directory')
    lookup = load_lookup(args.frozen_lookup)
    cfg, factory, rng = load_project(args.cfg_file, args.data_root)
    if cfg.CLASS_NAMES != ['Car'] or cfg.OPTIMIZATION.BATCH_SIZE_PER_GPU != 2:
        raise ValueError('requires the original Car-only VirConv-T configuration with batch size per GPU 2')
    if cfg.DATA_CONFIG.DATA_PROCESSOR[-1].MAX_NUMBER_OF_VOXELS['test'] != 40000:
        raise ValueError('evaluation candidate assumes the original test center cap 40000')
    enabled = [a for a in cfg.DATA_CONFIG.DATA_AUGMENTOR.AUG_CONFIG_LIST
               if a.NAME not in cfg.DATA_CONFIG.DATA_AUGMENTOR.DISABLE_AUG_LIST]
    if [a.NAME for a in enabled] != ['gt_sampling', 'da_sampling', 'random_local_noise', 'random_world_rotation',
                                   'random_world_flip', 'random_world_scaling', 'random_local_trans', 'random_local_pyramid_aug']:
        raise ValueError('requires the frozen full VirConv-T augmentation chain')
    if enabled[4].ALONG_AXIS_LIST != ['x']:
        raise ValueError('frozen P6B supports the original x flip only')
    rng.seed(args.seed)
    initial = rng.capture()
    reference = factory()
    post_constructor = rng.capture()
    rng.restore(initial)
    traced = factory()
    if rng.hashes(post_constructor) != rng.hashes():
        raise AssertionError('constructor RNG states differ')
    for dataset in (reference, traced):
        if dataset.rot_num != 1 or not dataset.training or dataset.sample_id_list != frames:
            raise ValueError('must use original training=True, rot_num=1 and full train.txt')
    native_ids = [str(info['point_cloud']['lidar_idx']) for info in reference.kitti_infos]
    traced_ids = [str(info['point_cloud']['lidar_idx']) for info in traced.kitti_infos]
    if len(native_ids) != len(frames) or len(set(native_ids)) != len(frames) or set(native_ids) != set(frames) or native_ids != traced_ids:
        raise ValueError('train infos and original train list differ')
    indices = {frame: i for i, frame in enumerate(native_ids)}
    registry = Registry(lookup['models'], lookup['fixed_radius_camera_z_m'], traced.get_calib)
    native_records, native_samplers = install_reference_records(reference, rng)
    records, captures, samplers = install_group_trace(traced, registry, rng)
    order = [frames[i] for i in np.random.RandomState(args.seed).permutation(len(frames))[:args.max_frames]]
    size = cfg.DATA_CONFIG.DATA_PROCESSOR[-1].VOXEL_SIZE
    limits = cfg.DATA_CONFIG.POINT_CLOUD_RANGE
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir/'tests').mkdir()
    sources = [args.cfg_file, args.frame_list, args.frozen_lookup, Path(__file__),
               ROOT/'tools/experiments/v10/group_trace_s0.py', ROOT/'tools/experiments/v10/ray_expansion_s0.py',
               ROOT/'tools/experiments/v10/run_s0_train_capacity.py', ROOT/'pcdet/datasets/dataset.py',
               ROOT/'pcdet/datasets/kitti/kitti_dataset_mm.py', ROOT/'pcdet/datasets/augmentor/data_augmentor.py',
               ROOT/'pcdet/datasets/augmentor/database_sampler.py', ROOT/'pcdet/datasets/augmentor/augmentor_utils.py',
               ROOT/'pcdet/datasets/processor/data_processor.py', ROOT/'pcdet/datasets/processor/point_feature_encoder.py']
    sources += [ROOT/'tools/cfgs/dataset_configs/kitti_dataset.yaml',
                ROOT/'tools/experiments/v10/test_s0_group_check.py']
    sources += [args.data_root/p for p in cfg.DATA_CONFIG.INFO_PATH['train']]
    for augment in enabled:
        sources += [args.data_root/p for p in augment.get('DB_INFO_PATH', [])]
    protocol = dict(stage='S0-P6B', seed=args.seed, training=True, rot_num=1, center_max_voxels=16000,
                    final_max_voxels=24000, beta=.5, alpha=1., batch_size_for_cpu_collation=2,
                    evaluation_candidate=dict(center_max_voxels=40000, final_max_voxels=60000,
                                              implemented=False, requires_runtime_validation=True),
                    frozen_lookup=lookup, original_config=json.loads(json.dumps(cfg, default=str)),
                    requested_frames=order, source_sha256={str(p): digest(p) for p in sources},
                    budget='existing S0-P per-source-bin floor(0.5*center_voxel_count); majority ownership, smaller-bin tie',
                    eligibility='sides from discarded or center-cap-excluded groups cannot contribute',
                    features='native 8 features; side inherits its final center features; IDs are metadata only',
                    identity='every native stage/RNG/output plus disabled, zero radius, beta zero and normal center prefix',
                    execution='CPU preprocessing/collation; no detector or GPU forward/backward',
                    db_geometry='expand with source image_idx calibration before placement; fail if missing',
                    group_duplicate_policy='pyramid duplicate/branch gets its own trace ID, retaining original lineage',
                    numerical_tolerance='replayed center pose atol=1e-5, rtol=1e-6; actual center tensors remain bitwise native')
    protocol['metric_definitions'] = dict(valid_side_rate='valid eligible/in-range sides divided by twice post-discard source VP count',
        unique_new_voxel_rate='unique side voxels outside V0 divided by all unique valid side voxels',
        budget_fulfillment='retained new side voxels divided by sum of frozen per-source-bin budgets',
        final_cap_hit_rate='fraction final voxel count >= 24000; count equality alone does not prove truncation',
        source_growth='new side voxel majority source-bin ownership / native center voxel stored-slot majority source-bin ownership',
        augmented_position_growth='new side geometric-center bin count / native center geometric-center bin count')
    write_json(args.output_dir/'protocol.json', protocol)
    write_json(args.output_dir/'frozen_lookup.json', lookup)
    rows, source_rows, position_rows, batch_checks = [], [], [], []
    coverage = dict.fromkeys(COVERAGE, 0)
    db = dict(num_db_objects_with_vp=0, num_db_source_calib_loaded=0, num_db_groups_expanded=0, num_db_target_calib_misuse=0)
    pending, expanded = [], []
    max_error = 0.
    with (args.output_dir/'rng_stage_checks.jsonl').open('w', encoding='utf-8') as log, (args.output_dir/'db_source_checks.jsonl').open('w', encoding='utf-8') as db_log:
        for number, frame in enumerate(order):
            native_records.clear()
            records.clear()
            captures.clear()
            registry.clear()
            start = rng.capture()
            original = reference[indices[frame]]
            end = rng.capture()
            rng.restore(start)
            data = traced[indices[frame]]
            if rng.hashes(end) != rng.hashes() or native_records != records:
                # Identify the first differing stage without dumping large point arrays.
                first = next((a['stage'] for a, b in zip(native_records, records) if a != b), 'stage count/final RNG')
                raise AssertionError('native stage/RNG/point identity failed: '+first)
            if sampler_signature(native_samplers) != sampler_signature(samplers):
                raise AssertionError('database sampler states differ')
            assert_output_identity(original, data)
            if number == 0:
                generator = traced.data_processor.voxel_generator
                protocol['voxel_backend'] = dict(wrapper=type(generator).__name__,
                    generator=type(getattr(generator, '_voxel_generator', generator)).__name__,
                    spconv_version_branch=getattr(generator, 'spconv_ver', 'test_fixture'))
                protocol['runtime'] = dict(numpy=np.__version__, torch=getattr(rng.torch, '__version__', None))
                write_json(args.output_dir/'protocol.json', protocol)
            if not captures or captures[-1]['frame_id'] != str(data['frame_id']):
                raise AssertionError('capture does not match native returned frame')
            results, per_frame, per_source, per_position, identity, samples = expand_variants(data, captures[-1], registry, size, limits)
            for row in per_frame:
                row.update(requested_frame_id=frame, preprocessing_attempts=len(captures))
            rows.extend(per_frame)
            source_rows.extend(per_source)
            position_rows.extend(per_position)
            for key in coverage:
                coverage[key] += registry.coverage[key]
            for key in db:
                db[key] += registry.db[key]
            max_error = max(max_error, registry.max_center_error)
            log.write(json.dumps(dict(requested_frame_id=frame, returned_frame_id=str(data['frame_id']),
                                      identity=identity, matched=True, stages=records,
                                      coverage=registry.coverage, sampler_state_sha256=sampler_signature(samplers)))+'\n')
            log.flush()
            db_log.write(json.dumps(dict(requested_frame_id=frame, **registry.db, sources=registry.db_sources))+'\n')
            db_log.flush()
            if number < 3:
                for variant, sample in samples.items():
                    save_npz(args.output_dir/'tests'/('groups_{}_{}.npz'.format(frame, variant)), sample)
            pending.append(original)
            expanded.append(results)
            if len(pending) == 2:
                batch_checks.append(check_batch(traced, pending, expanded))
                pending, expanded = [], []
            print('[{}/{}] {} centers={} side={}'.format(number+1, len(order), frame,
                  len(data['voxel_coords_mm']), [r['num_hardware_kept_side_voxels'] for r in per_frame]), flush=True)
    if pending:
        batch_checks.append(check_batch(traced, pending, expanded))
    # Native directed operator checks, outside the measured traversal; RNG is restored.
    from .test_s0_group_check import directed_native_checks
    saved_rng = rng.capture()
    try:
        directed = directed_native_checks(factory, lookup, rng, coverage)
    finally:
        rng.restore(saved_rng)
    summary = aggregate(rows, source_rows, position_rows, coverage, directed)
    summary.update(database_checks=db, max_replayed_center_error_m=max_error,
                   cpu_collated_batches=len(batch_checks), all_cpu_batch_centers_identical=True,
                   resampled_requests=sum(r['preprocessing_attempts'] > 1 for r in rows[::3]),
                   protocol_sha256=digest(args.output_dir/'protocol.json'))
    if db['num_db_target_calib_misuse'] or db['num_db_objects_with_vp'] != db['num_db_source_calib_loaded']:
        raise AssertionError('DB source calibration check failed')
    directed_db = any(case.get('source_db_checks', {}).get('num_db_objects_with_vp', 0)
                      for case in directed.values())
    if not db['num_db_objects_with_vp'] and not directed_db:
        summary['status'] = 'REVIEW_REQUIRED'
        summary['database_vp_coverage_missing'] = True
    if summary['status'] == 'GO':
        summary['status'] = 'STRUCTURAL_PASS_SUPPORT_REVIEW'
    if len(order) < 128:
        summary['full_128_frame_gate_status'] = summary['status']
        summary['status'] = 'SMOKE_ONLY'
    write_csv(args.output_dir/'per_frame_view.csv', rows)
    write_csv(args.output_dir/'per_source_range.csv', source_rows)
    write_csv(args.output_dir/'per_augmented_range.csv', position_rows)
    write_json(args.output_dir/'tests/operator_coverage.json', dict(random_traversal=coverage, directed=directed))
    write_json(args.output_dir/'tests/batch_checks.json', batch_checks)
    write_json(args.output_dir/'summary.json', summary)
    report = ['# S0-P6B', '', 'Status: '+summary['status'],
              'Native center tensors and RNG: PASS. Group violations: 0.',
              'Train: Center16k + Final24k, beta=0.5, alpha=1. Evaluation 40k -> 60k is a candidate only.',
              'No detector, AP, GPU runtime or convergence was measured.', '',
              '| Model | Mean growth | Budget fulfillment | Source 40m+ side voxels | Final-position 40m+ side voxels |',
              '|---|---:|---:|---:|---:|']
    for variant, m in summary['models'].items():
        report.append('| {} | {} | {} | {} | {} |'.format(variant, m['growth']['mean'] if m['growth'] else None, m['budget_fulfillment'],
                       sum(r['kept_side_voxels'] for r in m['source_ranges'][2:]),
                       sum(r['kept_side_voxels'] for r in m['augmented_position_ranges'][2:])))
    report += ['', 'Read operator_coverage.json: random triggers and directed cases are reported separately.',
               'Eligible-conditioned valid side rate = valid sides / (2 * groups whose center is in the native retained voxel set).',
               '40m+ positive support is necessary, not a claim of sufficient magnitude; inspect both range tables.',
               'P6C is the next runtime check, not implemented here.']
    for variant, m in summary['models'].items():
        report.append('{} eligible-conditioned valid side rate: {}'.format(
            variant, m['eligible_conditioned_valid_side_rate']))
    (args.output_dir/'report.md').write_text('\n'.join(report)+'\n', encoding='utf-8')
    print('P6B {}: {}'.format(summary['status'], args.output_dir/'summary.json'))


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cfg-file', type=Path, default=ROOT/'tools/cfgs/models/kitti/VirConv-T.yaml')
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--frame-list', type=Path, required=True)
    p.add_argument('--frozen-lookup', type=Path, required=True, help='existing S0-P frozen_lookup.json')
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--seed', type=int, default=1024)
    p.add_argument('--max-frames', type=int, default=128)
    return p


if __name__ == '__main__':
    run(parser().parse_args())
