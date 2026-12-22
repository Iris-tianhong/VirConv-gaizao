"""Export rectified camera Z from a trusted original PENet C2 checkpoint."""
import argparse
import hashlib
import inspect
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch

from pcdet.utils.calibration_kitti import Calibration
from .geometry import H, W, PROTOCOL, crop, sparse16

SOURCE = Path(__file__).resolve().parents[2] / 'PENet'


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def load_model(path):
    sys.path.insert(0, str(SOURCE))
    from model import PENet_C2
    from metrics import Result
    opts = SimpleNamespace(network_model='pe', dilation_rate=2,
                           convolutional_layer_encoding='xyz')
    model = PENet_C2(opts)
    # Old training archives also pickle argparse.Namespace and metrics.Result.
    if hasattr(torch.serialization, 'safe_globals') and 'weights_only' in inspect.signature(torch.load).parameters:
        with torch.serialization.safe_globals([argparse.Namespace, Result]):
            ckpt = torch.load(str(path), map_location='cpu', weights_only=True)
    else:
        ckpt = torch.load(str(path), map_location='cpu')
    state = {}
    for key, tensor in ckpt['model'].items():
        key = key[7:] if key.startswith('module.') else key
        if key in state:
            raise ValueError('Duplicate key ' + key)
        state[key] = tensor
    expected = model.state_dict()
    fixed = {'encoder3', 'encoder5', 'encoder7'}
    unused = {layer + '.' + suffix for layer in ('dimhalf_s2', 'att_12')
              for suffix in ('0.weight', '1.weight', '1.bias', '1.running_mean',
                             '1.running_var', '1.num_batches_tracked')}
    missing = set(expected) - set(state)
    extra = set(state) - set(expected)
    if len(expected) != 447 or missing - fixed or extra - unused:
        raise ValueError(f'Expected full PENet C2. Missing {sorted(missing)}, extra {sorted(extra)}')
    model.load_state_dict({k: state[k] if k in state else v for k, v in expected.items()}, strict=True)
    audit = dict(epoch=int(ckpt.get('epoch', -1)), sha256=sha256(path),
                 loaded=447-len(missing), fixed_rebuilt=sorted(missing),
                 ignored_training_only=sorted(extra))
    print('Strict C2 load:', audit, flush=True)
    return model.cuda().eval(), audit


def write_json(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2), encoding='utf-8')
    tmp.replace(path)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', required=True, type=Path)
    parser.add_argument('--penet', required=True, type=Path)
    parser.add_argument('--cache', required=True, type=Path)
    parser.add_argument('--max-frames', type=int)
    args = parser.parse_args()
    if args.max_frames is not None and args.max_frames < 1:
        parser.error('Expected positive frame count')
    ids = (args.data_root / 'ImageSets/val.txt').read_text().split()
    if len(ids) != 3769 or len(set(ids)) != len(ids) or not all(len(i)==6 and i.isdigit() for i in ids):
        raise ValueError('Unexpected validation split')
    if not torch.cuda.is_available():
        raise RuntimeError('Use the VirConv CUDA environment')
    model, audit = load_model(args.penet)
    from CoordConv import AddCoordsNp
    pos = AddCoordsNp(H, W).call().transpose(2, 0, 1).copy()
    # Reproduce original training geometry channels. Real projections use per-frame P2.
    lines = (SOURCE / 'dataloaders/calib_cam_to_cam.txt').read_text().splitlines()
    vals = next(line.split()[1:] for line in lines if line.startswith('P_rect_02:'))
    K = np.array(vals, np.float32).reshape(3, 4)[:, :3].copy()
    K[:2, 2] -= [13., 11.5]
    inputs = dict(position=torch.from_numpy(pos)[None].cuda(), K=torch.from_numpy(K)[None].cuda())
    root = args.data_root / 'training'
    meta = dict(protocol=PROTOCOL, penet=audit, root=str(args.data_root.resolve()),
                split_sha256=sha256(args.data_root / 'ImageSets/val.txt'))
    manifest = args.cache / 'manifest.json'
    if manifest.exists():
        if json.loads(manifest.read_text()) != meta:
            raise ValueError('Cache provenance differs. Choose a new --cache directory.')
    else:
        args.cache.mkdir(parents=True, exist_ok=True)
        if any(args.cache.iterdir()):
            raise ValueError('Refusing unrecognized nonempty cache')
        write_json(manifest, meta)

    ids = ids[:args.max_frames]
    reused = 0
    for i, fid in enumerate(ids, 1):
        path = args.cache / (fid + '.npy')
        if path.exists():
            depth = np.load(str(path), allow_pickle=False)
            reused += 1
        else:
            with Image.open(root / 'image_2' / (fid + '.png')) as image:
                rgb = np.asarray(image.convert('RGB'))
            cal = Calibration(root / 'calib' / (fid + '.txt'))
            raw = np.fromfile(str(root / 'velodyne' / (fid + '.bin')), np.float32).reshape(-1, 4)
            sparse = sparse16(cal, rgb.shape, raw)
            if not np.any(sparse > 0):
                raise ValueError('Empty projected input ' + fid)
            top, left = crop(rgb.shape)
            patch = rgb[top:top+H, left:left+W].transpose(2, 0, 1).copy()
            inputs['rgb'] = torch.from_numpy(patch)[None].float().cuda()
            inputs['d'] = torch.from_numpy(sparse)[None, None].cuda()
            depth = model(inputs)[0, 0].detach().float().cpu().numpy()
        if (depth.shape != (H, W) or depth.dtype != np.float32 or
                not np.isfinite(depth).all() or not (depth > 0).any()):
            raise ValueError('Invalid camera Z at ' + fid)
        if not path.exists():
            tmp = path.with_suffix('.tmp')
            with tmp.open('wb') as f:
                np.save(f, depth, allow_pickle=False)
            tmp.replace(path)
        if i == 1 or i % 100 == 0 or i == len(ids):
            print(f'{i}/{len(ids)} PENet16 {fid} reused={reused}', flush=True)


if __name__ == '__main__':
    main()
