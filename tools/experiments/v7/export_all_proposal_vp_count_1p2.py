"""Export exact 1.2x-initial-box VP counts for every valid proposal.

The sidecar is label blind and exists solely to deploy the VP-GP-P0.4 rule to
matched and unmatched proposals before WBF.  No detector source is changed.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from .diagnose_vp_geometry_distortion import scaled_box_mask
from .export_all_proposal_geometry import load_label_blind_export, sha256_file
from .screen_road_cues import source_masks


def count_virtual_points(candidate_points, initial_box):
    inside = scaled_box_mask(candidate_points[:, :3], initial_box, 1.2)
    virtual, _ = source_masks(candidate_points)
    return int(np.count_nonzero(inside & virtual))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--proposal_npz', type=Path, required=True)
    parser.add_argument('--kitti_root', type=Path, required=True)
    parser.add_argument('--output_dir', type=Path, required=True)
    parser.add_argument('--max_frames', type=int, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    from scipy.spatial import cKDTree

    proposal_path = args.proposal_npz.resolve()
    export = load_label_blind_export(proposal_path)
    frame_count, proposal_count = export['valid'].shape
    process_count = (frame_count if args.max_frames is None else
                     min(frame_count, args.max_frames))
    counts = np.full((frame_count, proposal_count), -1, dtype=np.int32)
    processed = np.zeros(frame_count, dtype=bool)
    failures = []
    point_dir = args.kitti_root.resolve() / 'training' / 'velodyne_depth'
    for frame_index in range(process_count):
        frame_id = str(export['frame_id'][frame_index])
        point_path = point_dir / (frame_id + '.npy')
        if not point_path.is_file():
            failures.append({'frame_id': frame_id, 'reason': 'missing point file'})
            continue
        try:
            points = np.load(point_path, allow_pickle=False).astype(np.float32, copy=False)
            source_masks(points)
            tree = cKDTree(points[:, :2])
            for proposal_index in np.flatnonzero(export['valid'][frame_index]):
                box = export['initial_rois'][frame_index, proposal_index]
                radius = 0.6 * float(np.hypot(box[3], box[4]))
                candidate = np.asarray(
                    tree.query_ball_point(box[:2], radius), dtype=np.int64)
                counts[frame_index, proposal_index] = count_virtual_points(
                    points[candidate], box)
            processed[frame_index] = True
        except Exception as error:
            failures.append({'frame_id': frame_id, 'reason': str(error)})

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    sidecar_path = output_dir / 'all_proposal_vp_count_1p2.npz'
    np.savez_compressed(
        sidecar_path,
        frame_id=export['frame_id'],
        valid=export['valid'],
        processed_frame=processed,
        vp_count=counts,
        proposal_npz_sha256=np.asarray(sha256_file(proposal_path)),
        selection_scale=np.asarray(1.2),
    )
    valid_counts = counts[export['valid'] & processed[:, None]]
    summary = {
        'status': ('complete' if process_count == frame_count and not failures
                   else 'partial'),
        'scope': 'all_valid_proposals_label_blind_exact_1p2_initial_box',
        'proposal_npz': str(proposal_path),
        'proposal_npz_sha256': sha256_file(proposal_path),
        'sidecar_sha256': sha256_file(sidecar_path),
        'frame_count': frame_count,
        'processed_frame_count': int(processed.sum()),
        'valid_proposal_count': int(export['valid'].sum()),
        'exported_valid_count': int(len(valid_counts)),
        'negative_valid_count': int(np.count_nonzero(valid_counts < 0)),
        'selection_scale': 1.2,
        'failed_frame_count': len(failures),
        'failed_frames_first_20': failures[:20],
        'label_blind_inputs': ['frame_id', 'valid', 'initial_rois'],
    }
    (output_dir / 'summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
