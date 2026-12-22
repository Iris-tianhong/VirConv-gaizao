"""Replay frozen P1 and attach post-StVD, pre-voxelization support counts."""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

from .export_v6_xy_predictability import source_hashes
from .run_v6_quick_oracle import frame_id_from_batch, sha256_file
from .v6_quick_oracle import write_json
from .v6_xy_predictability import FEATURE_NAMES
from .v6_xy_route_eval import load_export
from .v6_evidence_support import (
    SUPPORT_NAMES, SUPPORT_REPLAY_KEYS, check_replay, count_points,
    support_features,
)


class PointCapture:
    """Instance-local observer: copy only, no random operations or input changes."""

    def __init__(self, dataset):
        self.encoder = dataset.point_feature_encoder
        self.original = self.encoder.forward
        self.frame = None
        self.encoder.forward = self.forward

    def forward(self, data_dict):
        if self.frame is not None:
            raise ValueError('unconsumed point capture; workers must be zero')
        params = np.asarray(data_dict['transform_param'], dtype=np.float64).copy()
        self.frame = {'frame_id': str(data_dict['frame_id']), 'params': params, 'points': []}
        for k in range(len(params)):
            suffix = '' if k == 0 else str(k)
            self.frame['points'].append((
                data_dict['points' + suffix][:, :3].copy(),
                data_dict['points_mm' + suffix][:, :3].copy(),
            ))
        return self.original(data_dict)

    def take(self, frame_id):
        frame, self.frame = self.frame, None
        if frame is None or frame['frame_id'] != frame_id:
            raise ValueError('point capture/frame alignment failed')
        return frame

    def close(self):
        self.encoder.forward = self.original


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--p1_export_dir', required=True)
    parser.add_argument('--cfg_file', default='tools/cfgs/models/kitti/VirConv-T.yaml')
    parser.add_argument('--ckpt', default='output/cfgs/models/kitti/VirConv-T/default/ckpt/checkpoint_epoch_60.pth')
    parser.add_argument('--max_samples', type=int, default=0)
    parser.add_argument('--output_dir', required=True)
    args = parser.parse_args()
    if args.max_samples < 0:
        parser.error('max_samples must be nonnegative')
    out, p1_dir = Path(args.output_dir), Path(args.p1_export_dir)
    out.mkdir(parents=True, exist_ok=False)
    started = time.time()
    capture = None
    try:
        p1_path = p1_dir / 'proposals.npz'
        p1_sha = sha256_file(p1_path)
        export = load_export(p1_path)
        seed = int(export['seed'])
        old_hashes = json.loads((p1_dir / 'source_hashes.json').read_text(encoding='utf-8'))
        before = source_hashes(args)
        if before != old_hashes['before'] or before != old_hashes['after']:
            raise ValueError('P1 source/config/checkpoint mismatch; preserve exact P1 version and paths')
        if tuple(export['feature_names']) != FEATURE_NAMES or len(export['frame_id']) != 3769:
            raise ValueError('requires full original 8D P1 export')
        added_paths = ['tools/experiments/export_v6_evidence_support.py',
                       'tools/experiments/v6_evidence_support.py',
                       'pcdet/datasets/dataset.py', 'pcdet/datasets/augmentor/X_transform.py']
        added_hashes = {p: sha256_file(p) for p in added_paths}
        write_json(out / 'arguments.json', vars(args))

        from pcdet.config import cfg, cfg_from_yaml_file
        from pcdet.datasets import build_dataloader
        from pcdet.datasets.augmentor.X_transform import X_TRANS
        from pcdet.models import build_network, load_data_to_gpu
        from pcdet.utils import common_utils
        import torch

        logger = common_utils.create_logger(out / 'run.log', rank=0)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        cfg_from_yaml_file(args.cfg_file, cfg)
        if not cfg.DATA_CONFIG.get('LATER_FUSION', True) or cfg.CLASS_NAMES != ['Car']:
            raise ValueError('P2-A freezes late fusion and Car-only evaluation')
        dataset, loader, _ = build_dataloader(
            dataset_cfg=cfg.DATA_CONFIG, class_names=cfg.CLASS_NAMES,
            batch_size=1, dist=False, workers=0, logger=logger, training=False)
        if len(dataset) != 3769:
            raise ValueError('requires same 3769-frame dataset')
        model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=dataset)
        model.load_params_from_file(filename=args.ckpt, logger=logger, to_cpu=False)
        model.cuda()
        model.eval()
        model.roi_head.v6q_export_enabled = True
        capture = PointCapture(dataset)
        inverse = X_TRANS()
        limit = min(args.max_samples, 3769) if args.max_samples else 3769
        counts_l, counts_v, transforms = [], [], []
        max_differences = {}
        for index, batch in enumerate(loader):
            if index >= limit:
                break
            load_data_to_gpu(batch)
            with torch.no_grad():
                _, _, returned = model(batch)
            frame_id = frame_id_from_batch(returned)
            observed_points = capture.take(frame_id)
            payload = returned['v6q_payload']
            array = lambda key: payload[key][0].detach().cpu().numpy()
            initial = array('initial_rois')[:, :7]
            valid = np.isfinite(initial).all(axis=1) & (initial[:, 3:6] > 0).all(axis=1)
            proposal_scores = array('initial_proposal_scores').reshape(-1)
            observed = {
                'frame_id': np.asarray(frame_id), 'proposal_id': array('proposal_ids'),
                'initial_rois': initial, 'valid': valid,
                'proposal_scores': proposal_scores,
            }
            if tuple(observed) != SUPPORT_REPLAY_KEYS:
                raise ValueError('support replay dependency set changed')
            differences = check_replay({k: export[k][index] for k in observed}, observed)
            for key, value in differences.items():
                max_differences[key] = max(max_differences.get(key, 0), value)
            params = observed_points['params']
            if params.shape != (int(cfg.DATA_CONFIG.ROT_NUM), 3):
                raise ValueError('unexpected transformation shape')
            per_l, per_v = [], []
            # Count against the OLD boxes to keep the regions exactly paired.
            regions = export['initial_rois'][index]
            for k, (lidar, virtual) in enumerate(observed_points['points']):
                def to_original(points):
                    if len(points) == 0:
                        return points
                    return inverse.backward_with_param({
                        'points': points.copy(), 'transform_param': params[k].copy(),
                    })['points']
                per_l.append(count_points(to_original(lidar), regions, valid))
                per_v.append(count_points(to_original(virtual), regions, valid))
            counts_l.append(np.stack(per_l, axis=-1))
            counts_v.append(np.stack(per_v, axis=-1))
            transforms.append(params)
            logger.info('P2-A support %d/%d frame=%s replay passed', index + 1, limit, frame_id)
        if len(counts_l) != limit:
            raise ValueError('incomplete support export')
        n_l, n_v = np.stack(counts_l), np.stack(counts_v)
        if source_hashes(args) != before or sha256_file(p1_path) != p1_sha:
            raise ValueError('P1 inputs changed during export')
        if {p: sha256_file(p) for p in added_paths} != added_hashes:
            raise ValueError('support source changed during export')
        np.savez_compressed(
            out / 'support.npz', frame_id=export['frame_id'][:limit],
            proposal_id=export['proposal_id'][:limit], seed=export['seed'],
            split_sha256=export['split_sha256'], p1_npz_sha256=np.asarray(p1_sha),
            n_l=n_l, n_v=n_v, support_features=support_features(n_l, n_v),
            feature_names=np.asarray(SUPPORT_NAMES), transform_param=np.stack(transforms))
        write_json(out / 'summary.json', {
            'status': 'complete', 'seed': seed, 'scene_count': limit,
            'scope': 'smoke_only' if args.max_samples else 'full_export',
            'p1_npz_sha256': p1_sha, 'split_sha256': str(export['split_sha256']),
            'support_npz_sha256': sha256_file(out / 'support.npz'),
            'p1_source_hashes': before, 'support_source_hashes': added_hashes,
            'max_replay_abs': max_differences, 'runtime_seconds': time.time() - started,
            'replay_scope': list(SUPPORT_REPLAY_KEYS),
            'roi_replay_note': (
                'Historical P1 RoI boxes/scores remain immutable and are not replayed; '
                'the custom CUDA RoI path was empirically non-repeatable while stage-0 '
                'proposals and scores remained paired.'),
            'count_boundary': 'inclusive oriented 3D initial proposal',
            'point_stage': 'after StVD, before point_feature_encoder and voxelization',
        })
    except Exception as error:
        write_json(out / 'summary.json', {'status': 'invalid', 'reason': str(error)})
        raise
    finally:
        if capture is not None:
            capture.close()


if __name__ == '__main__':
    main()
