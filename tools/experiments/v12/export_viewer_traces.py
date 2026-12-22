"""Convert v12 masks to existing Visualization traces, checking original IDs."""
import argparse
import json
from pathlib import Path

import numpy as np


def export(result, bundle, output):
    result, bundle, output = Path(result), Path(bundle), Path(output)
    meta = json.loads((bundle / 'metadata.json').read_text(encoding='utf-8'))
    virtual = np.load(str(bundle / 'virtual_points.npy'), allow_pickle=False)
    original = np.asarray(meta['virtual_original_ids'], dtype=np.int64)
    with np.load(str(result), allow_pickle=False) as data:
        points = data['source_points']
        expected = np.flatnonzero(points[:, -1] == 1)
        if (str(meta['frame_id']) != result.stem or not np.array_equal(original, expected) or
                not np.array_equal(virtual[:, :3], points[original, :3])):
            raise ValueError('Bundle frame/ordered original virtual points do not match v12 source')
        real = np.load(str(bundle / 'lidar_points.npy'), allow_pickle=False)
        if not np.array_equal(real[:, :3], points[points[:, -1] == 2, :3]):
            raise ValueError('Bundle real points do not match v12 source')
        vids = data['virtual_ids']
        raw_ids = np.searchsorted(original, vids)
        if not np.array_equal(original[raw_ids], vids):
            raise ValueError('Invalid v12 original IDs')
        traces = []
        labels = [('random', 'v12 随机采样'), ('density', 'v12 虚拟点密度'),
                  ('weighted', 'v12 密度加真实点支持'), ('depth', 'v12 深度冲突降优先级')]
        for index, (name, label) in enumerate(labels):
            if 'keep_' + name not in data.files:
                continue
            keep = data['keep_' + name]
            if keep.dtype != np.bool_ or keep.shape != (len(vids),):
                raise ValueError('Invalid keep mask')
            trace_meta = dict(frame_id=str(meta['frame_id']), entity='point', layer=label,
                              branch=name, coordinate_frame='raw_lidar', training=False,
                              raw_id_mapping=True, source='v12 offline sampling, NOT detector capture',
                              alignment_method='exact ordered source row IDs and XYZ checked against bundle',
                              range_note='Only v12 in-range virtual points; range exclusion is not deletion')
            traces.append(('input_points_{:02d}_{}.npz'.format(index, name), dict(
                metadata=np.array(json.dumps(trace_meta, ensure_ascii=False)),
                input_points=points[vids], output_points=points[vids[keep]],
                kept_input_ids=np.flatnonzero(keep), raw_virtual_ids=raw_ids,
                original_mm_ids=vids)))
    if not traces:
        raise ValueError('No v12 keep masks')
    if output.exists() and any(output.iterdir()):
        raise ValueError('Use a new or empty output directory')
    output.mkdir(parents=True, exist_ok=True)
    for filename, arrays in traces:
        np.savez_compressed(str(output / filename), **arrays)
    print('Verified frame {}: wrote {} strategies to {}'.format(meta['frame_id'], len(traces), output))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--result', required=True)
    parser.add_argument('--bundle-frame', required=True)
    parser.add_argument('--output-dir', required=True)
    args = parser.parse_args()
    export(args.result, args.bundle_frame, args.output_dir)
