"""Audit the specific KITTI Car checkpoint before deserializing or running it."""
import hashlib
import inspect
from pathlib import Path

import torch

DEFAULT = Path('pretrained/voxel_rcnn_car_84.54.pth')
# Fingerprint of the local download, not a publisher-signed checksum.
SHA256 = 'e384e1c1f694054fded332d6a98dc99c7abd3a83be6269d110364bc2f42cb946'
FIRST = 'backbone_3d.conv_input.0.weight'


def read_state(path):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != SHA256:
        raise ValueError(f'Expected voxel_rcnn_car_84.54.pth (SHA256 {SHA256}), got {digest}')
    options = {'weights_only': True} if 'weights_only' in inspect.signature(torch.load).parameters else {}
    state = torch.load(str(path), map_location='cpu', **options)['model_state']
    if len(state) != 257 or tuple(state[FIRST].shape) != (3, 3, 3, 4, 16):
        raise ValueError('Unexpected state count or source spconv layout')
    for key, value in state.items():
        if not torch.isfinite(value).all():
            raise ValueError('Non-finite weights in ' + key)
    return state


def load_checked(model, path):
    state = read_state(path)
    target = model.state_dict()
    missing = sorted(target.keys() - state.keys())
    extra = sorted(state.keys() - target.keys())
    if missing or extra:
        raise ValueError(f'Checkpoint mismatch, missing={missing}, unexpected={extra}')

    # Detect the installed spconv layout once. Square kernels still need reordering.
    layouts = {'KKKIO': (0, 1, 2, 3, 4), 'KKKOI': (0, 1, 2, 4, 3), 'OKKKI': (4, 0, 1, 2, 3)}
    matches = [name for name, axes in layouts.items()
               if state[FIRST].permute(axes).shape == target[FIRST].shape]
    if len(matches) != 1:
        raise ValueError(f'Unknown spconv weight shape {target[FIRST].shape}')
    layout = matches[0]
    kernels = 0
    for key, value in state.items():
        if value.ndim == 5:
            value = value.permute(layouts[layout]).contiguous()
            state[key] = value
            kernels += 1
        dest = target[key]
        if value.shape != dest.shape or value.dtype != dest.dtype:
            raise ValueError(f'{key}: {value.shape} {value.dtype} vs {dest.shape} {dest.dtype}')
    model.load_state_dict(state, strict=True)
    audit = dict(sha256=SHA256, strict=True, states=len(state), spconv_layout=layout,
                 spconv_kernels=kernels, global_step=int(state['global_step'].item()))
    return audit
