"""Offline DINOv2 ViT-S/14 patch feature extraction and caching for KITTI."""
import argparse
import functools
import importlib
import inspect
import json
import math
import os
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
PATCH_STRIDE = 14
EMBED_DIM = 384


def _ensure_torch_compat_for_dinov2():
    """Provide PyTorch < 2.0 fallbacks for torch.inference_mode and F.scaled_dot_product_attention."""
    if not hasattr(torch, 'inference_mode'):
        torch.inference_mode = torch.no_grad

    if not hasattr(F, 'scaled_dot_product_attention'):
        def _sdpa_fallback(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None):
            l_q, l_k = query.size(-2), key.size(-2)
            scale_factor = (1.0 / math.sqrt(query.size(-1))) if scale is None else scale
            attn_weight = torch.matmul(query, key.transpose(-2, -1)) * scale_factor
            if is_causal:
                causal_mask = torch.ones(l_q, l_k, dtype=torch.bool, device=query.device).tril(diagonal=0)
                attn_weight = attn_weight.masked_fill(~causal_mask, float('-inf'))
            if attn_mask is not None:
                if attn_mask.dtype == torch.bool:
                    attn_weight = attn_weight.masked_fill(~attn_mask, float('-inf'))
                else:
                    attn_weight = attn_weight + attn_mask
            attn_weight = torch.softmax(attn_weight, dim=-1)
            if dropout_p and dropout_p > 0.0:
                attn_weight = F.dropout(attn_weight, p=dropout_p)
            return torch.matmul(attn_weight, value)

        F.scaled_dot_product_attention = _sdpa_fallback

    if 'torch._tensor' not in sys.modules:
        try:
            importlib.import_module('torch._tensor')
        except ImportError:
            tensor_mod = types.ModuleType('torch._tensor')
            tensor_mod.Tensor = torch.Tensor

            def _rebuild_from_type_v2(func, new_type, args, state):
                ret = func(*args)
                if type(ret) is not new_type:
                    ret = ret.as_subclass(new_type)
                if state:
                    if hasattr(torch._utils, '_set_obj_state'):
                        ret = torch._utils._set_obj_state(ret, state)
                    elif isinstance(state, dict):
                        ret.__dict__.update(state)
                return ret

            tensor_mod._rebuild_from_type_v2 = _rebuild_from_type_v2
            sys.modules['torch._tensor'] = tensor_mod

    if 'antialias' not in inspect.signature(F.interpolate).parameters:
        _orig_interpolate = F.interpolate

        @functools.wraps(_orig_interpolate)
        def _interpolate_no_antialias(*args, **kwargs):
            kwargs.pop('antialias', None)
            return _orig_interpolate(*args, **kwargs)

        F.interpolate = _interpolate_no_antialias


def load_dinov2_vits14(repo_dir=None, ckpt_path=None, device='cuda'):
    """Load frozen DINOv2 ViT-S/14 from local repo+ckpt or torch.hub."""
    _ensure_torch_compat_for_dinov2()
    root_dir = Path(__file__).resolve().parent.parent
    default_repo = root_dir / 'pretrained' / 'dinov2-main'
    default_ckpt = root_dir / 'pretrained' / 'dinov2_vits14_pretrain.pth'

    resolved_repo = Path(repo_dir) if repo_dir is not None else (default_repo if default_repo.is_dir() else None)
    if resolved_repo is not None and (resolved_repo / 'dinov2-main' / 'hubconf.py').is_file():
        resolved_repo = resolved_repo / 'dinov2-main'
    resolved_ckpt = Path(ckpt_path) if ckpt_path is not None else (default_ckpt if default_ckpt.is_file() else None)

    if resolved_repo is not None and (resolved_repo / 'hubconf.py').is_file():
        if resolved_ckpt is not None and resolved_ckpt.is_file():
            model = torch.hub.load(str(resolved_repo), 'dinov2_vits14', source='local', pretrained=False)
            state = torch.load(str(resolved_ckpt), map_location='cpu')
            if isinstance(state, dict) and 'model' in state and 'patch_embed.proj.weight' not in state:
                state = state['model']
            model.load_state_dict(state, strict=True)
        else:
            model = torch.hub.load(str(resolved_repo), 'dinov2_vits14', source='local', pretrained=True)
    else:
        if resolved_ckpt is not None and resolved_ckpt.is_file():
            model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14', pretrained=False)
            state = torch.load(str(resolved_ckpt), map_location='cpu')
            model.load_state_dict(state, strict=True)
        else:
            model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14', pretrained=True)

    model.eval()
    model.requires_grad_(False)
    model.to(device)
    return model


def preprocess_image(img_path, scale=1.0, stride=PATCH_STRIDE, device='cuda'):
    """Load RGB PNG, optionally scale, ImageNet-normalize, and right/bottom zero-pad to multiple of stride."""
    with Image.open(img_path) as pil_img:
        rgb = np.asarray(pil_img.convert('RGB'), dtype=np.float32) / 255.0

    h_orig, w_orig = rgb.shape[:2]
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device)  # (1, 3, H, W)

    if abs(scale - 1.0) > 1e-6:
        h_scaled = int(round(h_orig * scale))
        w_scaled = int(round(w_orig * scale))
        tensor = F.interpolate(tensor, size=(h_scaled, w_scaled), mode='bilinear', align_corners=False)
    else:
        h_scaled, w_scaled = h_orig, w_orig

    mean = tensor.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = tensor.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
    tensor = (tensor - mean) / std

    h_pad = int(math.ceil(h_scaled / float(stride)) * stride)
    w_pad = int(math.ceil(w_scaled / float(stride)) * stride)
    pad_bottom = h_pad - h_scaled
    pad_right = w_pad - w_scaled
    if pad_bottom > 0 or pad_right > 0:
        tensor = F.pad(tensor, (0, pad_right, 0, pad_bottom), mode='constant', value=0.0)

    info = {
        'orig_hw': [int(h_orig), int(w_orig)],
        'scaled_hw': [int(h_scaled), int(w_scaled)],
        'pad_hw': [int(h_pad), int(w_pad)],
        'feat_hw': [int(h_pad // stride), int(w_pad // stride)],
    }
    return tensor, info


@torch.no_grad()
def extract_patch_features(model, padded_tensor, stride=PATCH_STRIDE):
    """Return normalized last-layer patch tokens shaped (384, H_pad/14, W_pad/14) in fp16."""
    _, _, h_pad, w_pad = padded_tensor.shape
    hf, wf = h_pad // stride, w_pad // stride
    out = model.forward_features(padded_tensor)
    patch_tokens = out['x_norm_patchtokens']  # (1, Hf * Wf, 384)
    if patch_tokens.shape != (1, hf * wf, EMBED_DIM):
        raise RuntimeError(f'Unexpected token shape {tuple(patch_tokens.shape)}, expected (1, {hf * wf}, {EMBED_DIM})')
    feat = patch_tokens.reshape(1, hf, wf, EMBED_DIM).permute(0, 3, 1, 2).squeeze(0).contiguous()
    return feat.to(dtype=torch.float16).cpu().numpy()


def atomic_save_npy(dst_path, array):
    tmp_path = dst_path.with_name(f'{dst_path.stem}.tmp.{os.getpid()}.npy')
    try:
        np.save(str(tmp_path), array)
        os.replace(str(tmp_path), str(dst_path))
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def process_split(model, split_dir, scale=1.0, out_dir_name=None, out_split_dir=None, num_shards=1, shard_id=0,
                  overwrite=False, sample_ids=None, max_images=None, device='cuda'):
    img_dir = split_dir / 'image_2'
    if not img_dir.is_dir():
        print(f'[Skip] Missing image directory: {img_dir}', flush=True)
        return None

    dir_name = out_dir_name or f'image_feat_dinov2_vits14_s{scale:.1f}'
    out_dir = (out_split_dir if out_split_dir is not None else split_dir) / dir_name
    out_dir.mkdir(parents=True, exist_ok=True)

    if sample_ids is not None:
        all_files = [img_dir / f'{sid}.png' for sid in sample_ids]
        for p in all_files:
            if not p.is_file():
                raise FileNotFoundError(f'Missing requested image: {p}')
    else:
        all_files = sorted(img_dir.glob('*.png'))

    if max_images is not None:
        all_files = all_files[:max_images]

    shard_files = all_files[shard_id::num_shards]
    total = len(shard_files)
    saved_count = 0
    skipped_count = 0
    sample_shapes = {}
    t0 = time.time()

    for idx, img_path in enumerate(shard_files, 1):
        stem = img_path.stem
        out_path = out_dir / f'{stem}.npy'
        if not overwrite and out_path.is_file() and out_path.stat().st_size > 128:
            skipped_count += 1
            if idx == total:
                elapsed = max(time.time() - t0, 1e-6)
                print(f'[{split_dir.name} shard {shard_id}/{num_shards}] {idx}/{total} '
                      f'saved={saved_count} skipped={skipped_count} ({idx / elapsed:.1f} img/s)', flush=True)
            continue

        tensor, shape_info = preprocess_image(img_path, scale=scale, stride=PATCH_STRIDE, device=device)
        feat = extract_patch_features(model, tensor, stride=PATCH_STRIDE)
        atomic_save_npy(out_path, feat)
        saved_count += 1
        key = f"{shape_info['orig_hw']}->{shape_info['pad_hw']}->{shape_info['feat_hw']}"
        sample_shapes[key] = sample_shapes.get(key, 0) + 1

        if idx == 1 or idx % 100 == 0 or idx == total:
            elapsed = max(time.time() - t0, 1e-6)
            rate = idx / elapsed
            print(f'[{split_dir.name} shard {shard_id}/{num_shards}] {idx}/{total} '
                  f'saved={saved_count} skipped={skipped_count} ({rate:.1f} img/s)', flush=True)

    if shard_id == 0:
        meta_path = out_dir / 'meta.json'
        if not sample_shapes and meta_path.is_file():
            try:
                sample_shapes = json.loads(meta_path.read_text(encoding='utf-8')).get('observed_shape_mappings', {})
            except Exception:
                sample_shapes = {}
        meta = {
            'model_name': 'dinov2_vits14',
            'hub_repo': 'facebookresearch/dinov2',
            'embed_dim': EMBED_DIM,
            'stride': PATCH_STRIDE,
            'scale': float(scale),
            'dtype': 'float16',
            'pad_mode': 'right_bottom_zero',
            'pad_after_normalize': True,
            'imagenet_mean': list(IMAGENET_MEAN),
            'imagenet_std': list(IMAGENET_STD),
            'split': split_dir.name,
            'total_images_in_split': len(all_files),
            'observed_shape_mappings': sample_shapes,
        }
        meta_path = out_dir / 'meta.json'
        tmp_meta = out_dir / f'meta.json.tmp.{os.getpid()}'
        tmp_meta.write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')
        os.replace(str(tmp_meta), str(meta_path))

    return {
        'out_dir': str(out_dir),
        'total_shard': total,
        'saved': saved_count,
        'skipped': skipped_count,
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=Path('data/kitti'),
                        help='KITTI root directory containing training/ and testing/')
    parser.add_argument('--out-root', type=Path, default=None,
                        help='Optional separate output root (defaults to --data-root)')
    parser.add_argument('--splits', nargs='+', default=['training', 'testing'],
                        choices=['training', 'testing'], help='Dataset splits to cache')
    parser.add_argument('--scale', type=float, default=1.0,
                        help='Image resize factor before 14x padding (default: 1.0, reserved: 2.0)')
    parser.add_argument('--out-dir-name', type=str, default=None,
                        help='Override output directory name (default: image_feat_dinov2_vits14_s{scale})')
    parser.add_argument('--repo-dir', type=Path, default=None,
                        help='Local DINOv2 repository directory (defaults to pretrained/dinov2-main if present)')
    parser.add_argument('--ckpt', type=Path, default=None,
                        help='Local dinov2_vits14_pretrain.pth path (defaults to pretrained/ if present)')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--num-shards', type=int, default=1, help='Total shards for multi-GPU parallel runs')
    parser.add_argument('--shard-id', type=int, default=0, help='0-indexed shard ID for this worker')
    parser.add_argument('--sample-ids', nargs='*', default=None, help='Optional specific frame IDs (e.g. 000000)')
    parser.add_argument('--max-images', type=int, default=None, help='Optional cap on number of images per split')
    parser.add_argument('--overwrite', action='store_true', help='Recompute existing .npy feature files')
    args = parser.parse_args()
    if args.scale <= 0 or not math.isfinite(args.scale):
        parser.error('--scale must be positive and finite')
    if args.num_shards < 1 or not (0 <= args.shard_id < args.num_shards):
        parser.error('Require num_shards >= 1 and 0 <= shard_id < num_shards')
    return args


def main():
    args = parse_args()
    model = load_dinov2_vits14(repo_dir=args.repo_dir, ckpt_path=args.ckpt, device=args.device)
    for split in args.splits:
        split_dir = args.data_root / split
        out_split_dir = (args.out_root / split) if args.out_root is not None else split_dir
        process_split(
            model=model,
            split_dir=split_dir,
            scale=args.scale,
            out_dir_name=args.out_dir_name,
            out_split_dir=out_split_dir,
            num_shards=args.num_shards,
            shard_id=args.shard_id,
            overwrite=args.overwrite,
            sample_ids=args.sample_ids,
            max_images=args.max_images,
            device=args.device,
        )


if __name__ == '__main__':
    main()
