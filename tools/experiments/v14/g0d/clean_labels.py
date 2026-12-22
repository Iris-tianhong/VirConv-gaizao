"""Conservative semantic-conflict ablation, preserving original XYZ and validation labels."""
import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from tools.experiments.g0d.export import CLASSES, project

# Road, sidewalk and terrain are all retained: the target is ground geometry.
NON_GROUND = [i for i in range(19) if i not in (0, 1, 9)]


def decide(probabilities, valid, boundary, depth_gap):
    """Fixed experimental rule; semantic confidence is not correctness probability."""
    finite = np.isfinite(probabilities).all(1)
    safe = np.where(np.isfinite(probabilities), probabilities, 0).astype(np.float32)
    classes = safe.argmax(1)
    conflict = valid & finite & np.isin(classes, NON_GROUND) & (safe.max(1) >= .9)
    safe_gap = np.where(np.isfinite(depth_gap), depth_gap, np.inf)
    reject = conflict & ~boundary & (safe_gap <= .3)
    return reject, conflict, classes


def sample(root, probability_root, fid, xyz):
    base = root / 'training'
    raw = np.fromfile(str(base/'velodyne'/(fid+'.bin')), np.float32).reshape(-1, 4)
    distance, ids = cKDTree(raw[:, :3]).query(xyz)
    if np.any(distance > 1e-5):
        raise ValueError('Labels are not original measured points: '+fid)
    uv, depth = project(raw[:, :3], base/'calib'/(fid+'.txt'))
    with Image.open(str(base/'image_2'/(fid+'.png'))) as im:
        width, height = im.size
    # Memory mapping avoids loading each full 19-channel image into RAM.
    probability = np.load(str(probability_root/(fid+'.npy')), mmap_mode='r')
    if probability.shape != (height, width, 19):
        raise ValueError('Expected original H x W x 19 Cityscapes trainId map: '+fid)
    valid = (np.isfinite(uv).all(1) & (depth > 0) & (uv[:, 0] >= 0) &
             (uv[:, 0] < width) & (uv[:, 1] >= 0) & (uv[:, 1] < height))
    pixels = np.zeros((len(raw), 2), np.int64)
    pixels[valid] = np.floor(uv[valid]).astype(np.int64)
    visible = valid[ids]
    x, y = pixels[ids].T
    sampled = np.full((len(xyz), 19), np.nan, np.float32)
    sampled[visible] = probability[y[visible], x[visible]]
    # Validate all pixels in chunks, with bounded RAM; fail rather than silently filter.
    class_map = np.empty((height, width), np.uint8)
    for start in range(0, height, 16):
        block = np.asarray(probability[start:start+16], dtype=np.float32)
        if (not np.isfinite(block).all() or block.min() < 0 or block.max() > 1 or
                not np.allclose(block.sum(2), 1, atol=.005)):
            raise ValueError('Invalid probability map: '+fid)
        class_map[start:start+16] = block.argmax(2)
    zbuffer = np.full((height, width), np.inf)
    np.minimum.at(zbuffer, (pixels[valid, 1], pixels[valid, 0]), depth[valid])
    gap = np.full(len(xyz), np.nan)
    gap[visible] = depth[ids[visible]] - zbuffer[y[visible], x[visible]]
    boundary = np.zeros(len(xyz), bool)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            boundary[visible] |= (class_map[np.clip(y[visible]+dy, 0, height-1),
                                          np.clip(x[visible]+dx, 0, width-1)] !=
                                  class_map[y[visible], x[visible]])
    return sampled, visible, boundary, gap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit-bundle', type=Path, help='Local 30-frame rule check only')
    parser.add_argument('--data-root', type=Path)
    parser.add_argument('--probabilities', type=Path)
    parser.add_argument('--labels', type=Path)
    parser.add_argument('--train-ids', type=Path, help='Only these IDs may change')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Choose a NEW output directory; originals are never overwritten')
    if args.audit_bundle:
        if any((args.data_root, args.probabilities, args.labels, args.train_ids)):
            parser.error('Audit mode cannot be combined with full-data arguments')
        files = sorted((args.audit_bundle/'frames').glob('*/audit.npz'))
        if not files:
            parser.error('No audit frames found')
        jobs = [(p.parent.name, p) for p in files]
        train_ids = set(fid for fid, _ in jobs)
    else:
        if not all((args.data_root, args.probabilities, args.labels, args.train_ids)):
            parser.error('Full mode requires --data-root --probabilities --labels --train-ids')
        listed = args.train_ids.read_text().split()
        train_ids = set(listed)
        if not listed or len(train_ids) != len(listed):
            parser.error('Empty or duplicate training IDs')
        jobs = [(p.stem, p) for p in sorted(args.labels.glob('*.npy'))]
        if not train_ids.issubset(set(fid for fid, _ in jobs)):
            parser.error('Some training IDs have no original labels')
    args.out.mkdir(parents=True)
    (args.out/'masks').mkdir()
    metadata = dict(status='incomplete', mode='audit_only' if args.audit_bundle else 'train_only',
                    sources={k: str(v.absolute()) for k, v in vars(args).items()
                             if isinstance(v, Path) and k != 'out'},
                    rule=dict(non_ground_classes=[CLASSES[i] for i in NON_GROUND],
                              confidence=.9, boundary='3x3 same argmax class', max_depth_gap=.3),
                    warning='Semantic conflicts are experimental exclusions, not verified errors. '
                            'Same-pixel depth test cannot rule out all occlusion.',
                    train_ids=sorted(train_ids))
    meta_path = args.out/'metadata.json'
    meta_path.write_text(json.dumps(metadata, indent=2))
    rows = []
    for index, (fid, path) in enumerate(jobs):
        filtering = fid in train_ids
        if args.audit_bundle:
            with np.load(str(path)) as saved:
                xyz = saved['xyz']
                rejected, conflict, classes = decide(
                    saved['probabilities'], saved['projection_valid'],
                    saved['semantic_boundary'], saved['same_pixel_depth_gap'])
        else:
            xyz = np.load(str(path))
            if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
                raise ValueError('Invalid Nx3 labels: '+fid)
            rejected = conflict = np.zeros(len(xyz), bool)
            classes = np.full(len(xyz), -1, np.int8)
            if filtering and len(xyz):
                rejected, conflict, classes = decide(*sample(args.data_root, args.probabilities, fid, xyz))
        target = args.out/(fid+'.npy')
        if filtering:
            np.save(str(target), xyz[~rejected])
            np.savez_compressed(str(args.out/'masks'/(fid+'.npz')),
                                rejected=rejected, conflict=conflict, classes=classes,
                                source_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        else:
            shutil.copyfile(str(path), str(target))
            if hashlib.sha256(path.read_bytes()).digest() != hashlib.sha256(target.read_bytes()).digest():
                raise ValueError('Unchanged label copy differs: '+fid)
        if not np.array_equal(np.load(str(target)), xyz[~rejected]):
            raise ValueError('Output XYZ/order differs: '+fid)
        for lo, hi in ((0, 30), (30, 50), (50, 70.4)):
            mask = (xyz[:, 0] >= lo) & (xyz[:, 0] < hi)
            rows.append(dict(frame=fid,filtered=filtering,distance=lo,total=int(mask.sum()),
                             conflict=int((mask & conflict).sum()),removed=int((mask & rejected).sum()),
                             retained=int((mask & ~rejected).sum())))
        if (index+1) % 50 == 0 or index+1 == len(jobs):
            print('Verified {}/{} frames'.format(index+1, len(jobs)), flush=True)
    with (args.out/'summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metadata.update(status='complete', frames=len(jobs), filtered_frames=len(train_ids),
                    unchanged_frames=len(jobs)-len(train_ids),
                    removed=sum(r['removed'] for r in rows))
    meta_path.write_text(json.dumps(metadata, indent=2))
    print('Complete. Removed in model X range:', metadata['removed'])


if __name__ == '__main__':
    main()
