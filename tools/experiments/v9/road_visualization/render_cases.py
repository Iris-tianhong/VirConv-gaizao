"""Stage B: reconstruct selected leave-one-out folds, verify, then render PNGs."""

import argparse
import json
from pathlib import Path

import numpy as np

from ..road_completion_r0_core import (
    angle_error_degrees, fit_height_plane, load_road_points, patch_bounds,
    plane_heights, reliability_first_guided_fit)
from ..road_completion_r1_holdout import (
    build_propagated_chains, group_patch_points, reliable_seed_models)
from ..road_completion_r1_extreme_sparse import nearest_preceding_model
from .geometry_analysis import pyplot
from .chinese_labels import translate_figure
from .summarize_visualization import (
    PATCH_SIZE, REGION, REGULARIZATION, number, read_csv, sha256, write_csv)


def bounds_for(key):
    return patch_bounds(key[0], key[1], REGION[0], REGION[2], *PATCH_SIZE)


def reconstruct_fold(road_points, case, tolerance=1e-6):
    """Only preceding chain members influence the hidden target prediction."""
    groups = group_patch_points(road_points, REGION, PATCH_SIZE)
    key = (int(case['patch_x']), int(case['patch_y']))
    points = groups.get(key, np.empty((0, 3)))
    if len(points) != int(case['point_count']):
        raise ValueError('target point count differs from CSV')
    hi = int(case['holdout_index'])
    if not 0 <= hi < len(points):
        raise ValueError('holdout index out of range')
    holdout = points[hi]
    expected_xyz = [number(case['holdout_' + axis + '_m']) for axis in 'xyz']
    if not np.allclose(holdout, expected_xyz, rtol=0., atol=tolerance):
        raise ValueError('holdout coordinates/order differ from CSV')
    # Remove the entire target from upstream chain construction: prevents even
    # accidental future dependence on the target's hidden observation.
    upstream = {k: v for k, v in groups.items() if k[0] < key[0]}
    chains = build_propagated_chains(upstream, REGION, PATCH_SIZE)
    chain = chains.get(key[1], {})
    neighbor, predecessor = chain.get(key[0] - 1), chain.get(key[0] - 2)
    inputs = np.delete(points, hi, axis=0)
    sparse = fit_height_plane(inputs) if case['experiment'] == 'R1' else None
    bounds = bounds_for(key)
    guided, diagnostics = reliability_first_guided_fit(
        inputs, sparse, neighbor, predecessor, bounds,
        neighbor['bounds'] if neighbor is not None else bounds,
        regularization=REGULARIZATION)
    models = {'sparse_fit': sparse, 'neighbor': neighbor, 'similarity_guided': guided}
    gaps = {'neighbor': 1 if neighbor is not None else None,
            'similarity_guided': 1 if neighbor is not None else None}
    if case['experiment'] == 'R1-E':
        local, local_gap = nearest_preceding_model(reliable_seed_models(upstream, min_seed_points=4), key)
        seed, seed_gap = nearest_preceding_model(reliable_seed_models(upstream), key)
        models.update(recursive_r05=guided, nearest_n4_local=local, nearest_n20_seed=seed)
        gaps.update(recursive_r05=1 if neighbor is not None else None,
                    nearest_n4_local=local_gap, nearest_n20_seed=seed_gap)
    expected = json.loads(case['expected_predictions_json'])
    checks = []
    for method, reference in sorted(expected.items()):
        model = models[method]
        if (model is not None) != reference['valid']:
            raise ValueError('%s availability differs from CSV' % method)
        predicted = float(plane_heights(model['coefficients'], holdout[None, :2])[0]) if model else None
        error = abs(predicted - holdout[2]) if model else None
        if model and (not np.isclose(predicted, reference['predicted_z_m'], rtol=0., atol=tolerance)
                      or not np.isclose(error, reference['absolute_error_m'], rtol=0., atol=tolerance)):
            raise ValueError('%s prediction differs from CSV: computed=%s expected=%s' % (
                method, predicted, reference['predicted_z_m']))
        origin = min(chain) if neighbor is not None else None
        recursive = method in ('similarity_guided', 'recursive_r05', 'neighbor')
        checks.append({'method': method, 'valid': model is not None,
                       'predicted_z_m': predicted, 'absolute_error_m': error,
                       'source_target_distance_m': 5. * gaps[method] if model and gaps.get(method) else None,
                       'chain_origin_patch_x': origin if recursive else None,
                       'chain_length_patches': key[0] - origin if recursive and origin is not None else None,
                       'chain_length_definition': 'target index minus first of initial seed pair' if recursive else '',
                       'propagation_steps_after_seed_pair': max(0, key[0] - origin - 1)
                       if recursive and origin is not None else None})
    return {'key': key, 'points': points, 'inputs': inputs, 'holdout': holdout,
            'groups': groups, 'upstream': upstream, 'chains': chains,
            'chain': chain, 'bounds': bounds, 'models': models,
            'diagnostics': diagnostics, 'checks': checks}


def geometry_rows(scene):
    rows = []
    seeds = reliable_seed_models(scene['upstream'])
    # Only independent reliable measured pairs are H1 evidence; propagated
    # pairs are exported separately and explicitly identified.
    pairs = []
    for key, model in sorted(seeds.items()):
        previous = seeds.get((key[0] - 1, key[1]))
        if previous is not None:
            pairs.append(('reliable_source_source', key, model, previous))
    for ix, model in sorted(scene['chain'].items()):
        if ix >= scene['key'][0]:
            continue
        previous = scene['chain'].get(ix - 1)
        if previous is not None:
            pairs.append(('chain_source_source', (ix, scene['key'][1]), model, previous))
    # A target normal is shown only when >3 retained points fit a plane.
    sparse = scene['models']['sparse_fit']
    if len(scene['inputs']) > 3 and sparse is not None and scene['models']['neighbor'] is not None:
        pairs.append(('target_neighbor_retained_only', scene['key'], sparse, scene['models']['neighbor']))
    for kind, key, model, previous in pairs:
        bounds = bounds_for(key)
        xy = np.column_stack((np.full(9, bounds[0]), np.linspace(bounds[2], bounds[3], 9)))
        rows.append({'pair_type': kind, 'patch_x': key[0], 'patch_y': key[1],
                     'angle_deg': angle_error_degrees(model['coefficients'], previous['coefficients']),
                     'boundary_gap_m': float(np.mean(np.abs(plane_heights(model['coefficients'], xy)
                                                            - plane_heights(previous['coefficients'], xy)))),
                     'rmse_m': model['rmse'],
                     'slope': float(np.linalg.norm(model['coefficients'][:2])),
                     'slope_change': float(np.linalg.norm(model['coefficients'][:2]
                                                          - previous['coefficients'][:2]))})
    return rows


def save_figure(fig, path, plt):
    translate_figure(fig)
    top = .92 if fig._suptitle is not None else 1.
    fig.tight_layout(rect=(0., 0., 1., top))
    fig.savefig(str(path), dpi=160); plt.close(fig)


def render_scene(scene, raw, case, output_dir):
    plt = pyplot()
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.patches import Rectangle
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (register 3D on older matplotlib)
    key, bounds = scene['key'], scene['bounds']
    all_road = np.concatenate(list(scene['groups'].values())) if scene['groups'] else np.empty((0, 3))
    fig, ax = plt.subplots(figsize=(14, 4))
    counts = np.zeros((8, 13), dtype=int)
    for k, p in scene['groups'].items():
        counts[k[1], k[0]] = len(p)
    cmap = ListedColormap(['#bdbdbd', '#ed9c36', '#ead74e', '#a4d27a', '#267340'])
    norm = BoundaryNorm([0, 1, 4, 6, 20, 1000000], cmap.N)
    mesh = ax.pcolormesh(np.arange(5, 71, 5), np.arange(-8, 9, 2), counts,
                         cmap=cmap, norm=norm, edgecolors='white', linewidth=.5)
    cb = fig.colorbar(mesh, ax=ax, ticks=[.5, 2., 4.5, 12., 100.])
    cb.ax.set_yticklabels(['0', '1-3', '4-5', '6-19', '>=20'])
    if len(all_road):
        ax.scatter(all_road[:, 0], all_road[:, 1], s=1, color='black', alpha=.35)
    seeds = reliable_seed_models(scene['upstream'])
    for seed in seeds:
        b = bounds_for(seed)
        ax.add_patch(Rectangle((b[0], b[2]), 5, 2, fill=False, edgecolor='blue', linewidth=1.3))
    for iy, chain in scene['chains'].items():
        for ix in sorted(chain):
            if ix - 1 in chain and ix > min(chain) + 1 and ix < key[0]:
                ax.annotate('', (5 + ix * 5 + 2.5, -8 + iy * 2 + 1),
                            (5 + (ix - 1) * 5 + 2.5, -8 + iy * 2 + 1),
                            arrowprops={'arrowstyle': '->', 'color': 'navy', 'lw': .6})
    for x in (40, 50, 60, 70):
        ax.axvline(x, color='red', ls='--', lw=.7)
    ax.scatter([0], [0], marker='^', color='red', label='Ego')
    ax.add_patch(Rectangle((bounds[0], bounds[2]), 5, 2, fill=False, edgecolor='magenta', linewidth=2))
    ax.set_xlim(-2, 71); ax.set_ylim(-8, 8); ax.set_aspect('equal')
    ax.set_xlabel('LiDAR forward x (m)'); ax.set_ylabel('LiDAR lateral y (m)')
    ax.set_title('Fig.1 Density: boxes = upstream reliable seeds; arrows = upstream chain; counts include hidden point')
    ax.legend(); save_figure(fig, output_dir / 'density.png', plt)

    geometry = geometry_rows(scene)
    write_csv(output_dir / 'geometry_consistency.csv', geometry)
    fig, axes = plt.subplots(2, 2, figsize=(11, 6))
    for kind in ('reliable_source_source', 'chain_source_source', 'target_neighbor_retained_only'):
        rows = [r for r in geometry if r['pair_type'] == kind and r['patch_y'] == key[1]]
        for ax, field in zip(axes.ravel(), ('angle_deg', 'boundary_gap_m', 'rmse_m', 'slope_change')):
            ax.plot([5 + r['patch_x'] * 5 for r in rows], [r[field] for r in rows], '.-',
                    label=kind + (' (unavailable)' if not rows else ''))
            ax.set_xlabel('Shared boundary x (m)'); ax.set_ylabel(field); ax.legend(fontsize=6); ax.grid(alpha=.2)
    fig.suptitle('Fig.2 Geometry consistency (selected lateral band; target uses retained points only)')
    save_figure(fig, output_dir / 'geometry_consistency.png', plt)

    names = [('sparse_fit', 'Sparse Fit', 'royalblue'), ('neighbor', 'Neighbor', 'darkorange'),
             ('similarity_guided', 'R0.5 Guided', 'darkturquoise')]
    if case['experiment'] == 'R1-E':
        names += [('nearest_n4_local', 'Nearest N>=4', 'purple'), ('nearest_n20_seed', 'Nearest seed', 'brown')]
    x = np.arange(bounds[0], bounds[1] + .001, .25)
    y = np.arange(bounds[2], bounds[3] + .001, .25)
    xx, yy = np.meshgrid(x, y); xy = np.column_stack((xx.ravel(), yy.ravel()))
    context = raw[(raw[:, 0] >= bounds[0] - 10) & (raw[:, 0] < bounds[1] + 5)
                  & (raw[:, 1] >= bounds[2] - 2) & (raw[:, 1] < bounds[3] + 2)]
    # Context is original LiDAR (may include road); never mislabel all gray points as non-road.
    context = context[::max(1, int(np.ceil(len(context) / 10000.)))]
    band_road = all_road[(all_road[:, 0] >= bounds[0] - 10) & (all_road[:, 0] < bounds[1])
                         & (all_road[:, 1] >= bounds[2]) & (all_road[:, 1] < bounds[3])]
    band_road = band_road[~np.all(band_road == scene['holdout'], axis=1)]
    for filename, elevation, azimuth in [('surfaces_3d.png', 55, -65), ('surfaces_side.png', 5, -90)]:
        fig = plt.figure(figsize=(5 * len(names), 5))
        finite_z = list(band_road[:, 2]) + [scene['holdout'][2]]
        for method, _, _ in names:
            model = scene['models'].get(method)
            if model is not None:
                finite_z.extend(plane_heights(model['coefficients'], xy))
        zmin, zmax = min(finite_z) - .1, max(finite_z) + .1
        for index, (method, label, color) in enumerate(names, 1):
            ax = fig.add_subplot(1, len(names), index, projection='3d')
            ax.scatter(context[:, 0], context[:, 1], context[:, 2], s=1, c='gray', alpha=.15, label='Original LiDAR context')
            ax.scatter(band_road[:, 0], band_road[:, 1], band_road[:, 2], s=7, c='green', label='Retained road')
            h = scene['holdout']; ax.scatter([h[0]], [h[1]], [h[2]], marker='*', c='red', s=65, label='Hidden measurement')
            model = scene['models'].get(method)
            if model is not None:
                zz = plane_heights(model['coefficients'], xy).reshape(xx.shape)
                ax.plot_surface(xx, yy, zz, color=color, alpha=.5)
            ax.set_title(label + (' (unavailable)' if model is None else ''))
            ax.set_xlim(bounds[0] - 10, bounds[1]); ax.set_ylim(bounds[2], bounds[3]); ax.set_zlim(zmin, zmax)
            ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)'); ax.set_zlabel('z (m)')
            ax.view_init(elev=elevation, azim=azimuth); ax.legend(fontsize=6)
        fig.suptitle('Fig.3 Estimated surfaces, NOT new measurements. Axes in meters; display aspect not metric (no z rescaling).')
        save_figure(fig, output_dir / filename, plt)

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.scatter(band_road[:, 0], band_road[:, 2], color='green', s=9, label='Retained road (full band)')
    h = scene['holdout']; ax.scatter([h[0]], [h[2]], c='red', marker='*', s=90, label='Holdout')
    # Show the actual upstream frozen chain, with separate patch segments.
    for ix, model in sorted(scene['chain'].items()):
        if ix >= key[0]:
            continue
        b = bounds_for((ix, key[1])); xs = np.linspace(b[0], b[1], 21)
        ax.plot(xs, plane_heights(model['coefficients'], np.column_stack((xs, np.full(len(xs), h[1])))),
                color='gray', lw=1, label='Upstream chain at holdout y' if ix == min(scene['chain']) else None)
    for method, label, color in names:
        model = scene['models'].get(method)
        if model is not None:
            ax.plot(x, plane_heights(model['coefficients'], np.column_stack((x, np.full(len(x), h[1])))),
                    color=color, label=label + ' at holdout y')
        else:
            ax.plot([], [], color=color, label=label + ' unavailable')
    ax.axvspan(bounds[0], bounds[1], alpha=.08, color='blue')
    ax.set_xlabel('LiDAR forward x (m)'); ax.set_ylabel('Height z (m)')
    ax.set_title('Fig.4 Height profile: observed points are measurements; curves are estimates, not GT')
    ax.legend(fontsize=7); ax.grid(alpha=.2); save_figure(fig, output_dir / 'height_profile.png', plt)
    return geometry


def render(velodyne_dir, ground_dir, cases_csv, output_dir, tolerance=1e-6):
    cases = read_csv(cases_csv)
    output_dir.mkdir(parents=True, exist_ok=False)
    all_checks, all_geometry, failures = [], [], []
    for case in cases:
        name = '%s_%s_x%s_y%s' % (case['category'], case['frame_id'], case['patch_x'], case['patch_y'])
        try:
            path = velodyne_dir / (case['frame_id'] + '.bin')
            road, source = load_road_points(path, ground_dir, REGION, PATCH_SIZE)
            if case['expected_ground_source'] == 'unknown' or source != case['expected_ground_source']:
                raise ValueError('cannot verify original ground source: CSV=%s current=%s' % (
                    case['expected_ground_source'], source))
            scene = reconstruct_fold(road, case, tolerance)
            directory = output_dir / name; directory.mkdir()
            raw = np.fromfile(str(path), dtype=np.float32).reshape(-1, 4)
            geometry = render_scene(scene, raw, case, directory)
            for row in scene['checks']:
                all_checks.append(dict(row, case_id=name, frame_id=case['frame_id'], experiment=case['experiment']))
            all_geometry.extend(dict(row, case_id=name, frame_id=case['frame_id']) for row in geometry)
            provenance = {'case': case, 'ground_source': source,
                          'bin_sha256': sha256(path), 'checks': scene['checks'],
                          'coefficients': {method: model['coefficients'].tolist() if model else None
                                           for method, model in scene['models'].items()},
                          'input_points': scene['inputs'].tolist(), 'holdout': scene['holdout'].tolist(),
                          'diagnostics': {k: float(v) if isinstance(v, np.floating) else v
                                          for k, v in scene['diagnostics'].items()}}
            mask = ground_dir / (case['frame_id'] + '.npz')
            if mask.is_file():
                provenance['ground_mask_sha256'] = sha256(mask)
            (directory / 'reconstruction.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
            print('verified and rendered ' + name)
        except (ValueError, OSError, KeyError) as error:
            failures.append({'case_id': name, 'error': str(error)})
            print('FAILED %s: %s' % (name, error))
    write_csv(output_dir / 'reconstruction_checks.csv', all_checks)
    write_csv(output_dir / 'selected_geometry_consistency.csv', all_geometry)
    summary = {'requested_count': len(cases), 'rendered_count': len(cases) - len(failures),
               'failures': failures, 'cases_sha256': sha256(cases_csv),
               'absolute_tolerance_m': tolerance, 'chain_statistics_scope': 'selected folds only'}
    (output_dir / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    # Fig.6 cumulative distance is now measured correctly, but only for selected folds.
    plt = pyplot(); fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for method in sorted(set(r['method'] for r in all_checks)):
        for ax, field in zip(axes, ('source_target_distance_m', 'chain_length_patches')):
            rows = [r for r in all_checks if r['method'] == method and r['valid'] and r[field] is not None]
            ax.scatter([r[field] for r in rows], [r['absolute_error_m'] for r in rows], label=method)
    for ax, label in zip(axes, ('Immediate source-target gap (m)', 'Cumulative patches from first seed')):
        ax.set_xlabel(label); ax.set_ylabel('Selected fold absolute error (m)'); ax.legend(fontsize=6); ax.grid(alpha=.2)
    fig.suptitle('Fig.6 Selected illustrative folds only; NOT population chain-error statistics')
    save_figure(fig, output_dir / 'selected_propagation_error.png', plt)
    if failures:
        raise ValueError('%d cases failed; see %s' % (len(failures), output_dir / 'summary.json'))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--velodyne_dir', type=Path, required=True)
    parser.add_argument('--ground_dir', type=Path, required=True)
    parser.add_argument('--cases_csv', type=Path, required=True)
    parser.add_argument('--output_dir', type=Path, required=True)
    args = parser.parse_args()
    render(args.velodyne_dir, args.ground_dir, args.cases_csv, args.output_dir)


if __name__ == '__main__':
    main()
