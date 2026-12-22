"""Export a mini experiment's final KITTI predictions for the Windows viewer.

Run from the VirConv root: python -m tools.export_viewer_predictions --help
"""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment', type=Path, required=True)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--subset-dir', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--road-grid-dir', type=Path, help='Override saved road grid directory')
    p.add_argument('--frame-ids', type=Path, help='Optional subset of validation frame IDs')
    p.add_argument('--capture-input-traces', type=Path, help='Path to updated Visualization/stvd_tracker.py; capture same-run input selection')
    cache = p.add_mutually_exclusive_group()
    cache.add_argument('--density-cache-dir', type=Path, help='Existing exact density cache; defaults to protocol path')
    cache.add_argument('--no-density-cache', action='store_true', help='Explicitly recompute density without cache')
    a = p.parse_args()
    if a.output.exists():
        p.error('Choose a new output directory to preserve existing exports')
    import numpy as np
    import torch
    from pcdet.config import cfg, cfg_from_yaml_file
    from pcdet.datasets.kitti.kitti_dataset_mm import KittiDatasetMM
    from pcdet.models import build_network, load_data_to_gpu
    from pcdet.utils import common_utils

    protocol = json.loads((a.experiment / 'protocol.json').read_text())
    strategy = protocol.get('virtual_sampling', {}).get('strategy', 'original')
    if strategy not in ('original', 'density_far50', 'random_far50', 'density_20_40_60', 'density_ground10', 'density_road_mix'):
        raise ValueError('Unsupported sampling protocol: ' + strategy)
    is_density = strategy in ('density_far50', 'density_20_40_60', 'density_ground10', 'density_road_mix')
    cfg_from_yaml_file(str(a.experiment / 'effective_config.yaml'), cfg)
    dc = cfg.DATA_CONFIG
    if a.road_grid_dir:
        dc.V12_ROAD_GRID_DIR = str(a.road_grid_dir.resolve())
    dc.DATA_PATH = str(a.data_root.resolve())
    dc.DATA_SPLIT.test = 'val'
    dc.INFO_PATH.test = [str((a.subset_dir / 'kitti_infos_val.pkl').resolve())]
    dc.V12_VIRTUAL_SAMPLING = strategy
    dc.V12_DENSITY_RADIUS = protocol.get('virtual_sampling', {}).get('radius', 0.6)
    cache_path = None
    if a.density_cache_dir and not is_density:
        p.error('--density-cache-dir requires a density sampling experiment')
    if is_density and not a.no_density_cache:
        saved_path = protocol.get('virtual_sampling', {}).get('validation_cache')
        cache_path = a.density_cache_dir or (Path(saved_path) if saved_path else None)
        if cache_path is None or not cache_path.is_dir():
            p.error('Existing density cache not found; pass --density-cache-dir PATH or --no-density-cache')
    dc.V12_DENSITY_CACHE_DIR = str(cache_path.resolve()) if cache_path else None
    from tools.experiments.v12.density_cache import cache_stats
    cache_stats(reset=True)
    from tools.experiments.v12.ground_cache import ground_cache_stats
    ground_cache_stats(reset=True)
    print('Density cache: {}'.format(dc.V12_DENSITY_CACHE_DIR or 'disabled'), flush=True)
    common_utils.set_random_seed(protocol.get('seed', 666))
    logger = common_utils.create_logger()
    dataset = KittiDatasetMM(dc, cfg.CLASS_NAMES, training=False,
                             root_path=a.data_root.resolve(), logger=logger)
    if not dataset.kitti_infos:
        raise ValueError('Validation infos are empty or missing')
    if a.frame_ids:
        requested = {s.strip().zfill(6) for s in a.frame_ids.read_text().splitlines() if s.strip()}
        available = {str(x['point_cloud']['lidar_idx']).zfill(6) for x in dataset.kitti_infos}
        if requested - available:
            raise ValueError('IDs outside validation set: ' + str(sorted(requested - available)))
        dataset.kitti_infos = [x for x in dataset.kitti_infos
                               if str(x['point_cloud']['lidar_idx']).zfill(6) in requested]
    checkpoint = a.experiment / 'best.pth'
    model = build_network(cfg.MODEL, len(cfg.CLASS_NAMES), dataset)
    model.load_params_from_file(str(checkpoint), logger=logger, to_cpu=True)
    model.cuda().eval()
    a.output.mkdir(parents=True)
    ids = []
    from contextlib import nullcontext
    capture_context = nullcontext()
    if a.capture_input_traces:
        import importlib.util
        spec = importlib.util.spec_from_file_location('viewer_stvd_tracker', str(a.capture_input_traces))
        tracker = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tracker)
        capture_context = tracker.capture_input_only(a.output / 'traces')
    with torch.no_grad(), capture_context:
        for index in range(len(dataset)):
            batch = dataset.collate_batch([dataset[index]])
            load_data_to_gpu(batch)
            predictions, _, batch = model(batch)
            # Use the repository's final annotation conversion (including WBF),
            # rather than exporting an intermediate TTA branch.
            anno = dataset.generate_prediction_dicts(batch, predictions, dataset.class_names)[0]
            fid = str(anno['frame_id']).zfill(6)
            np.savez_compressed(a.output / (fid + '.npz'),
                                frame_id=np.array(fid), coordinate_frame=np.array('raw_lidar'),
                                boxes=anno['boxes_lidar'], scores=anno['score'],
                                names=np.asarray(anno['name'], dtype=str), boxes2d=anno['bbox'])
            ids.append(fid)
            if (index + 1) % 20 == 0 or index + 1 == len(dataset):
                print('Exported {}/{}'.format(index + 1, len(dataset)), flush=True)
                if is_density:
                    print('Density cache stats: {}'.format(cache_stats()), flush=True)
                    print('Ground cache stats: {}'.format(ground_cache_stats()), flush=True)
    digest = hashlib.sha256()
    with checkpoint.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    (a.output / 'manifest.json').write_text(json.dumps(dict(
        experiment=str(a.experiment), checkpoint_sha256=digest.hexdigest(),
        sampling=strategy, seed=protocol.get('seed', 666), frame_ids=ids,
        density_cache=dc.V12_DENSITY_CACHE_DIR, density_cache_stats=cache_stats(), ground_cache_stats=ground_cache_stats(),
        coordinate_frame='raw_lidar', box_format='x,y,z,l,w,h,yaw; center LiDAR',
        note='Final native postprocessing; subset runs may consume RNG differently from full validation'
    ), indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
