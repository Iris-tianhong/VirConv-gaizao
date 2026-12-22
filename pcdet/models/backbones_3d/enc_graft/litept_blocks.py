# Copyright (c) 2025 Photogrammetry and Remote Sensing Lab (LitePT, MIT License)
# Source repository: https://github.com/prs-eth/LitePT
# Reference commit: 436d04801c8151faebe66a1b2d368a9711e7e6aa
# Core files ported:
#   - litept/serialization/z_order.py (KeyLUT, xyz2key, key2xyz)
#   - litept/serialization/hilbert.py (encode / decode)
#   - litept/serialization/default.py (encode / decode)
#   - libs/pointrope/pointrope_cuda.py & libs/pointrope/pointrope_torch.py (PointROPE)
#   - litept/model.py (offset2batch, offset2bincount, batch2offset, Point,
#                      PointModule, PointSequential, PointROPEAttention, MLP, Block)
#
# Adaptation notes for VirConv-T sparse 3D backbone:
# 1. Uses compiled `pointrope` CUDA extension if installed, otherwise falls back
#    directly to the authors' `libs/pointrope/pointrope_torch.py::PointROPE`.
# 2. Uses `flash_attn.flash_attn_varlen_qkvpacked_func` when `flash_attn` is available
#    on CUDA (and `attn_backend` in ('auto', 'flash_attn')); otherwise uses segmented
#    `F.scaled_dot_product_attention` strictly within each `cu_seqlens` patch (compatible
#    with PyTorch 2.0.1+ without pulling the scene into global dense attention).
# 3. Wraps each stage with `LitePTStageAdapter` (shared stage `64 -> 96` input Linear,
#    `LitePT Block` x N with `enable_conv=False, enable_attn=True`, shared `96 -> 64`
#    output Linear + outer residual back into the original `spconv.SparseConvTensor`
#    via `replace_feature`, preserving row order, coordinates, `spatial_shape`, and
#    `indice_dict` inverse-conv mappings).

from collections import OrderedDict
import math
import sys
from typing import Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from ....utils.spconv_utils import replace_feature, spconv

try:
    from addict import Dict as AddictDict
except ImportError:
    class AddictDict(dict):
        """Minimal attribute-accessible dict fallback when `addict` is absent."""

        def __getattr__(self, key):
            try:
                return self[key]
            except KeyError as exc:
                raise AttributeError(key) from exc

        def __setattr__(self, key, value):
            self[key] = value

        def __delattr__(self, key):
            try:
                del self[key]
            except KeyError as exc:
                raise AttributeError(key) from exc

try:
    from timm.layers import DropPath
except Exception:
    def _drop_path(x: torch.Tensor, drop_prob: float = 0.0, training: bool = False) -> torch.Tensor:
        if drop_prob == 0.0 or not training:
            return x
        keep_prob = 1.0 - drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
        if keep_prob > 0.0:
            random_tensor.div_(keep_prob)
        return x * random_tensor

    class DropPath(nn.Module):
        def __init__(self, drop_prob: float = 0.0):
            super().__init__()
            self.drop_prob = float(drop_prob)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return _drop_path(x, self.drop_prob, self.training)

try:
    import flash_attn as _flash_attn_mod
    HAS_FLASH_ATTN = hasattr(_flash_attn_mod, "flash_attn_varlen_qkvpacked_func")
except Exception:
    _flash_attn_mod = None
    HAS_FLASH_ATTN = False

try:
    import pointrope as _pointrope_kernels
    HAS_POINTROPE_CUDA = True
except Exception:
    _pointrope_kernels = None
    HAS_POINTROPE_CUDA = False

_HAS_F_SDPA = hasattr(F, "scaled_dot_product_attention")


def _probe_sdpa_scale_kwarg() -> bool:
    if not _HAS_F_SDPA:
        return False
    try:
        _probe = torch.zeros((1, 1, 1, 1), dtype=torch.float32)
        F.scaled_dot_product_attention(_probe, _probe, _probe, scale=1.0)
        return True
    except (TypeError, AttributeError):
        return False


_SDPA_SUPPORTS_SCALE = _probe_sdpa_scale_kwarg()


# ---------------------------------------------------------------------------
# 1. LitePT Serialization (z_order.py, hilbert.py, default.py)
# ---------------------------------------------------------------------------


class KeyLUT:
    def __init__(self):
        r256 = torch.arange(256, dtype=torch.int64)
        r512 = torch.arange(512, dtype=torch.int64)
        zero = torch.zeros(256, dtype=torch.int64)
        device = torch.device("cpu")

        self._encode = {
            device: (
                self.xyz2key(r256, zero, zero, 8),
                self.xyz2key(zero, r256, zero, 8),
                self.xyz2key(zero, zero, r256, 8),
            )
        }
        self._decode = {device: self.key2xyz(r512, 9)}

    def encode_lut(self, device=torch.device("cpu")):
        if device not in self._encode:
            cpu = torch.device("cpu")
            self._encode[device] = tuple(e.to(device) for e in self._encode[cpu])
        return self._encode[device]

    def decode_lut(self, device=torch.device("cpu")):
        if device not in self._decode:
            cpu = torch.device("cpu")
            self._decode[device] = tuple(e.to(device) for e in self._decode[cpu])
        return self._decode[device]

    def xyz2key(self, x, y, z, depth):
        key = torch.zeros_like(x)
        for i in range(depth):
            mask = 1 << i
            key = (
                key
                | ((x & mask) << (2 * i + 2))
                | ((y & mask) << (2 * i + 1))
                | ((z & mask) << (2 * i + 0))
            )
        return key

    def key2xyz(self, key, depth):
        x = torch.zeros_like(key)
        y = torch.zeros_like(key)
        z = torch.zeros_like(key)
        for i in range(depth):
            x = x | ((key & (1 << (3 * i + 2))) >> (2 * i + 2))
            y = y | ((key & (1 << (3 * i + 1))) >> (2 * i + 1))
            z = z | ((key & (1 << (3 * i + 0))) >> (2 * i + 0))
        return x, y, z


_key_lut = KeyLUT()


def xyz2key(
    x: torch.Tensor,
    y: torch.Tensor,
    z: torch.Tensor,
    b: Optional[Union[torch.Tensor, int]] = None,
    depth: int = 16,
) -> torch.Tensor:
    EX, EY, EZ = _key_lut.encode_lut(x.device)
    x, y, z = x.long(), y.long(), z.long()

    mask = 255 if depth > 8 else (1 << depth) - 1
    key = EX[x & mask] | EY[y & mask] | EZ[z & mask]
    if depth > 8:
        mask = (1 << (depth - 8)) - 1
        key16 = EX[(x >> 8) & mask] | EY[(y >> 8) & mask] | EZ[(z >> 8) & mask]
        key = key16 << 24 | key

    if b is not None:
        b = b.long()
        key = b << 48 | key

    return key


def key2xyz(key: torch.Tensor, depth: int = 16):
    DX, DY, DZ = _key_lut.decode_lut(key.device)
    x, y, z = torch.zeros_like(key), torch.zeros_like(key), torch.zeros_like(key)

    b = key >> 48
    key = key & ((1 << 48) - 1)

    n = (depth + 2) // 3
    for i in range(n):
        k = key >> (i * 9) & 511
        x = x | (DX[k] << (i * 3))
        y = y | (DY[k] << (i * 3))
        z = z | (DZ[k] << (i * 3))

    return x, y, z, b


def _right_shift(binary, k=1, axis=-1):
    if binary.shape[axis] <= k:
        return torch.zeros_like(binary)
    slicing = [slice(None)] * len(binary.shape)
    slicing[axis] = slice(None, -k)
    return F.pad(binary[tuple(slicing)], (k, 0), mode="constant", value=0)


def _gray2binary(gray, axis=-1):
    shift = 2 ** (torch.tensor([gray.shape[axis]], dtype=torch.float32).log2().ceil().int().item() - 1)
    while shift > 0:
        gray = torch.logical_xor(gray, _right_shift(gray, shift))
        shift = shift // 2
    return gray


def hilbert_encode_(locs: torch.Tensor, num_dims: int, num_bits: int) -> torch.Tensor:
    orig_shape = locs.shape
    bitpack_mask = 1 << torch.arange(0, 8, device=locs.device)
    bitpack_mask_rev = bitpack_mask.flip(-1)

    if orig_shape[-1] != num_dims:
        raise ValueError(f"Expected locs last dim == {num_dims}, got {orig_shape[-1]}")
    if num_dims * num_bits > 63:
        raise ValueError(f"num_dims={num_dims} * num_bits={num_bits} > 63 bits")

    locs_uint8 = locs.long().view(torch.uint8).reshape((-1, num_dims, 8)).flip(-1)
    gray = (
        locs_uint8.unsqueeze(-1)
        .bitwise_and(bitpack_mask_rev)
        .ne(0)
        .byte()
        .flatten(-2, -1)[..., -num_bits:]
    )

    for bit in range(0, num_bits):
        for dim in range(0, num_dims):
            mask = gray[:, dim, bit]
            gray[:, 0, bit + 1 :] = torch.logical_xor(gray[:, 0, bit + 1 :], mask[:, None])
            to_flip = torch.logical_and(
                torch.logical_not(mask[:, None]).repeat(1, gray.shape[2] - bit - 1),
                torch.logical_xor(gray[:, 0, bit + 1 :], gray[:, dim, bit + 1 :]),
            )
            gray[:, dim, bit + 1 :] = torch.logical_xor(gray[:, dim, bit + 1 :], to_flip)
            gray[:, 0, bit + 1 :] = torch.logical_xor(gray[:, 0, bit + 1 :], to_flip)

    gray = gray.swapaxes(1, 2).reshape((-1, num_bits * num_dims))
    hh_bin = _gray2binary(gray)
    extra_dims = 64 - num_bits * num_dims
    padded = F.pad(hh_bin, (extra_dims, 0), "constant", 0)
    hh_uint8 = (padded.flip(-1).reshape((-1, 8, 8)) * bitpack_mask).sum(2).type(torch.uint8)
    hh_uint64 = hh_uint8.contiguous().view(torch.int64).reshape(-1)
    return hh_uint64


def z_order_encode(grid_coord: torch.Tensor, depth: int = 16) -> torch.Tensor:
    x, y, z = grid_coord[:, 0].long(), grid_coord[:, 1].long(), grid_coord[:, 2].long()
    return xyz2key(x, y, z, b=None, depth=depth)


def hilbert_encode(grid_coord: torch.Tensor, depth: int = 16) -> torch.Tensor:
    return hilbert_encode_(grid_coord, num_dims=3, num_bits=depth)


@torch.no_grad()
def encode(grid_coord: torch.Tensor, batch: Optional[torch.Tensor] = None, depth: int = 16, order: str = "z"):
    assert order in {"z", "z-trans", "hilbert", "hilbert-trans"}
    if order == "z":
        code = z_order_encode(grid_coord, depth=depth)
    elif order == "z-trans":
        code = z_order_encode(grid_coord[:, [1, 0, 2]], depth=depth)
    elif order == "hilbert":
        code = hilbert_encode(grid_coord, depth=depth)
    elif order == "hilbert-trans":
        code = hilbert_encode(grid_coord[:, [1, 0, 2]], depth=depth)
    else:
        raise NotImplementedError(order)
    if batch is not None:
        batch = batch.long()
        code = (batch << (depth * 3)) | code
    return code


# ---------------------------------------------------------------------------
# 2. PointROPE (libs/pointrope/pointrope_cuda.py & pointrope_torch.py)
# ---------------------------------------------------------------------------


class _PointROPECudaFunc(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tokens, positions, base, F0=1.0):
        ctx.save_for_backward(positions)
        ctx.saved_base = base
        ctx.saved_F0 = F0
        tokens = tokens.clone()
        _pointrope_kernels.pointrope(tokens.transpose(1, 2), positions, base, F0)
        return tokens

    @staticmethod
    def backward(ctx, grad_res):
        positions, base, F0 = ctx.saved_tensors[0], ctx.saved_base, ctx.saved_F0
        grad_in = grad_res.clone()
        _pointrope_kernels.pointrope(grad_in.transpose(1, 2), positions, base, -F0)
        return grad_in, None, None, None


class PointROPETorch(nn.Module):
    """Verbatim pure-PyTorch PointROPE from `libs/pointrope/pointrope_torch.py`."""

    def __init__(self, freq: float = 100.0, F0: float = 1.0):
        super().__init__()
        self.base = float(freq)
        self.F0 = float(F0)
        self.cache = {}

    def get_cos_sin(self, D: int, seq_len: int, device: torch.device, dtype: torch.dtype):
        key = (D, device, dtype)
        cached = self.cache.get(key, None)
        if cached is None or cached[0].shape[0] < seq_len:
            alloc_len = max(int(seq_len), 512)
            inv_freq = self.F0 / (self.base ** (torch.arange(0, D, 2, device=device, dtype=torch.float32) / D))
            t = torch.arange(alloc_len, device=device, dtype=inv_freq.dtype)
            freqs = torch.einsum("i,j->ij", t, inv_freq).to(dtype)
            freqs = torch.cat((freqs, freqs), dim=-1)
            cos = freqs.cos()
            sin = freqs.sin()
            self.cache[key] = (cos, sin)
        else:
            cos, sin = cached
        return cos, sin

    @staticmethod
    def rotate_half(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim=-1)

    def apply_rope1d(self, tokens: torch.Tensor, pos1d: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        assert pos1d.ndim == 2
        cos = F.embedding(pos1d, cos)[:, None, :, :]
        sin = F.embedding(pos1d, sin)[:, None, :, :]
        return (tokens * cos) + (self.rotate_half(tokens) * sin)

    def forward(self, tokens: torch.Tensor, positions: torch.Tensor, max_seqlen: Optional[int] = None):
        """
        tokens: [B, H, N, dim]
        positions: [B, N, 3] integer grid coordinates (x, y, z)
        """
        assert tokens.size(3) % 3 == 0, "number of dimensions should be a multiple of three"
        D = tokens.size(3) // 3
        assert D % 2 == 0, "per-axis RoPE dimension must be even"
        assert positions.ndim == 3 and positions.shape[-1] == 3
        pos_long = positions.long()
        if max_seqlen is None:
            seq_len = int(pos_long.max().item()) + 1 if pos_long.numel() > 0 else 1
        else:
            seq_len = int(max_seqlen) + 1
        cos, sin = self.get_cos_sin(D, seq_len, tokens.device, tokens.dtype)
        x, y, z = tokens.chunk(3, dim=-1)
        x = self.apply_rope1d(x, pos_long[:, :, 0], cos, sin)
        y = self.apply_rope1d(y, pos_long[:, :, 1], cos, sin)
        z = self.apply_rope1d(z, pos_long[:, :, 2], cos, sin)
        return torch.cat((x, y, z), dim=-1)


class PointROPE(nn.Module):
    """Dispatches to compiled `pointrope` CUDA kernel when available, else `PointROPETorch`."""

    def __init__(self, freq: float = 100.0, F0: float = 1.0, force_torch: bool = False):
        super().__init__()
        self.base = float(freq)
        self.F0 = float(F0)
        self.force_torch = bool(force_torch)
        self.torch_impl = PointROPETorch(freq=freq, F0=F0)

    def forward(self, tokens: torch.Tensor, positions: torch.Tensor, max_seqlen: Optional[int] = None):
        if HAS_POINTROPE_CUDA and (not self.force_torch) and tokens.is_cuda:
            return _PointROPECudaFunc.apply(tokens, positions.long().contiguous(), self.base, self.F0)
        return self.torch_impl(tokens, positions, max_seqlen=max_seqlen)


# ---------------------------------------------------------------------------
# 3. Point, PointSequential, PointROPEAttention, MLP, Block (litept/model.py)
# ---------------------------------------------------------------------------


@torch.no_grad()
def offset2bincount(offset: torch.Tensor) -> torch.Tensor:
    return torch.diff(
        offset, prepend=torch.tensor([0], device=offset.device, dtype=torch.long)
    )


@torch.no_grad()
def offset2batch(offset: torch.Tensor) -> torch.Tensor:
    bincount = offset2bincount(offset)
    return torch.arange(
        len(bincount), device=offset.device, dtype=torch.long
    ).repeat_interleave(bincount)


@torch.no_grad()
def batch2offset(batch: torch.Tensor, batch_size: Optional[int] = None) -> torch.Tensor:
    if batch_size is not None:
        counts = batch.long().bincount(minlength=int(batch_size))
    else:
        counts = batch.long().bincount()
    return torch.cumsum(counts, dim=0).long()


class Point(AddictDict):
    """Point structure from `litept/model.py`."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        batch_size = self.get("batch_size", None)
        if "batch" not in self.keys() and "offset" in self.keys():
            self["batch"] = offset2batch(self.offset)
        elif "offset" not in self.keys() and "batch" in self.keys():
            self["offset"] = batch2offset(self.batch, batch_size=batch_size)

    def serialization(self, order=("z",), depth: Optional[int] = None, shuffle_orders: bool = False):
        if isinstance(order, str):
            order = (order,)
        self["order"] = order
        assert "batch" in self.keys()
        if "grid_coord" not in self.keys():
            assert {"grid_size", "coord"}.issubset(self.keys())
            self["grid_coord"] = torch.div(
                self.coord - self.coord.min(0)[0], self.grid_size, rounding_mode="trunc"
            ).int()

        if depth is None:
            max_coord = int(self.grid_coord.max().item()) if self.grid_coord.numel() > 0 else 0
            depth = max(int(max_coord + 1).bit_length(), 1)
        self["serialized_depth"] = depth
        assert depth * 3 + len(self.offset).bit_length() <= 63
        assert depth <= 16

        code = [
            encode(self.grid_coord, self.batch, depth, order=order_) for order_ in order
        ]
        code = torch.stack(code)
        # Stable argsort ensures deterministic tie-breaking if duplicate grid coords ever occur.
        order_idx = torch.argsort(code, dim=1, stable=True)
        inverse = torch.zeros_like(order_idx).scatter_(
            dim=1,
            index=order_idx,
            src=torch.arange(0, code.shape[1], device=order_idx.device).repeat(
                code.shape[0], 1
            ),
        )

        if shuffle_orders and code.shape[0] > 1:
            perm = torch.randperm(code.shape[0], device=code.device)
            code = code[perm]
            order_idx = order_idx[perm]
            inverse = inverse[perm]

        self["serialized_code"] = code
        self["serialized_order"] = order_idx
        self["serialized_inverse"] = inverse

    def sparsify(self, pad: int = 96):
        assert {"feat", "batch"}.issubset(self.keys())
        if "grid_coord" not in self.keys():
            assert {"grid_size", "coord"}.issubset(self.keys())
            self["grid_coord"] = torch.div(
                self.coord - self.coord.min(0)[0], self.grid_size, rounding_mode="trunc"
            ).int()
        if "sparse_shape" in self.keys():
            sparse_shape = self.sparse_shape
        else:
            sparse_shape = torch.add(
                torch.max(self.grid_coord, dim=0).values, pad
            ).tolist()
        bsz = int(self.get("batch_size", int(self.batch.max().item()) + 1 if self.batch.numel() > 0 else 1))
        sparse_conv_feat = spconv.SparseConvTensor(
            features=self.feat,
            indices=torch.cat(
                [self.batch.unsqueeze(-1).int(), self.grid_coord[:, [2, 1, 0]].int()], dim=1
            ).contiguous(),
            spatial_shape=sparse_shape,
            batch_size=bsz,
        )
        self["sparse_shape"] = sparse_shape
        self["sparse_conv_feat"] = sparse_conv_feat

    @torch.no_grad()
    def get_padding_and_inverse(self, patch_size: int):
        pad_key = f"pad_{patch_size}"
        unpad_key = f"unpad_{patch_size}"
        cu_seqlens_key = f"cu_seqlens_{patch_size}"
        if (
            pad_key not in self.keys()
            or unpad_key not in self.keys()
            or cu_seqlens_key not in self.keys()
        ):
            offset = self.offset
            bincount = offset2bincount(offset)
            bincount_pad = (
                torch.div(
                    bincount + patch_size - 1,
                    patch_size,
                    rounding_mode="trunc",
                )
                * patch_size
            )
            # Only pad sample when number of active voxels in sample > patch_size
            mask_pad = bincount > patch_size
            bincount_pad = ~mask_pad * bincount + mask_pad * bincount_pad
            _offset = F.pad(offset, (1, 0))
            _offset_pad = F.pad(torch.cumsum(bincount_pad, dim=0), (1, 0))
            pad = torch.arange(_offset_pad[-1], device=offset.device)
            unpad = torch.arange(_offset[-1], device=offset.device)
            cu_seqlens = []
            for i in range(len(offset)):
                unpad[_offset[i] : _offset[i + 1]] += _offset_pad[i] - _offset[i]
                if bincount[i] != bincount_pad[i]:
                    rem = bincount[i] % patch_size
                    pad[
                        _offset_pad[i + 1] - patch_size + rem : _offset_pad[i + 1]
                    ] = pad[
                        _offset_pad[i + 1] - 2 * patch_size + rem : _offset_pad[i + 1] - patch_size
                    ]
                pad[_offset_pad[i] : _offset_pad[i + 1]] -= _offset_pad[i] - _offset[i]
                if _offset_pad[i] < _offset_pad[i + 1]:
                    cu_seqlens.append(
                        torch.arange(
                            _offset_pad[i],
                            _offset_pad[i + 1],
                            step=patch_size,
                            dtype=torch.int32,
                            device=offset.device,
                        )
                    )
            if len(cu_seqlens) > 0:
                cu_seq_tensor = F.pad(
                    torch.cat(cu_seqlens), (0, 1), value=int(_offset_pad[-1].item())
                )
            else:
                cu_seq_tensor = torch.zeros((1,), dtype=torch.int32, device=offset.device)

            self[pad_key] = pad
            self[unpad_key] = unpad
            self[cu_seqlens_key] = cu_seq_tensor
            # Populate original attribute names as well for upstream parity
            self["pad"] = pad
            self["unpad"] = unpad
            self["cu_seqlens_key"] = cu_seq_tensor
        return self[pad_key], self[unpad_key], self[cu_seqlens_key]


def _is_spconv_module(module: nn.Module) -> bool:
    if hasattr(spconv, "modules") and hasattr(spconv.modules, "is_spconv_module"):
        return spconv.modules.is_spconv_module(module)
    return isinstance(module, getattr(spconv, "SparseModule", ()))


class PointModule(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)


class PointSequential(PointModule):
    def __init__(self, *args, **kwargs):
        super().__init__()
        if len(args) == 1 and isinstance(args[0], OrderedDict):
            for key, module in args[0].items():
                self.add_module(key, module)
        else:
            for idx, module in enumerate(args):
                self.add_module(str(idx), module)
        for name, module in kwargs.items():
            if sys.version_info < (3, 6):
                raise ValueError("kwargs only supported in py36+")
            if name in self._modules:
                raise ValueError("name exists.")
            self.add_module(name, module)

    def __getitem__(self, idx):
        if not (-len(self) <= idx < len(self)):
            raise IndexError(f"index {idx} is out of range")
        if idx < 0:
            idx += len(self)
        it = iter(self._modules.values())
        for _ in range(idx):
            next(it)
        return next(it)

    def __len__(self):
        return len(self._modules)

    def add(self, module, name=None):
        if name is None:
            name = str(len(self._modules))
            if name in self._modules:
                raise KeyError("name exists")
        self.add_module(name, module)

    def forward(self, input):
        for _, module in self._modules.items():
            if isinstance(module, PointModule):
                input = module(input)
            elif _is_spconv_module(module):
                if isinstance(input, Point):
                    input.sparse_conv_feat = module(input.sparse_conv_feat)
                    input.feat = input.sparse_conv_feat.features
                else:
                    input = module(input)
            else:
                if isinstance(input, Point):
                    input.feat = module(input.feat)
                    if "sparse_conv_feat" in input.keys():
                        input.sparse_conv_feat = replace_feature(input.sparse_conv_feat, input.feat)
                elif isinstance(input, spconv.SparseConvTensor):
                    if input.indices.shape[0] != 0:
                        input = replace_feature(input, module(input.features))
                else:
                    input = module(input)
        return input


def segmented_sdpa_varlen(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    patch_size: int,
    scale: float,
    dropout_p: float = 0.0,
) -> torch.Tensor:
    """Exact non-causal segmented SDPA over `cu_seqlens` without scene-level dense attention.

    Args:
        q, k, v: [N_pad, H, D]
        cu_seqlens: [num_patches + 1] int32 cumulative sequence lengths.
        patch_size: target patch length K. Every segment has length K except
            at most B short segments where a sample had 0 < count < K voxels.
        scale: attention softmax scale (typically D ** -0.5).
        dropout_p: dropout probability (0.0 in eval).
    Returns:
        out: [N_pad, H, D]
    """
    n_total, num_heads, head_dim = q.shape
    if n_total == 0 or cu_seqlens.numel() <= 1:
        return q.new_zeros((n_total, num_heads, head_dim))

    default_scale = head_dim ** -0.5
    need_pre_scale = _HAS_F_SDPA and (not _SDPA_SUPPORTS_SCALE) and (abs(scale - default_scale) > 1e-12)
    if need_pre_scale:
        q = q * (scale / default_scale)

    def _call_sdpa(q_bhld: torch.Tensor, k_bhld: torch.Tensor, v_bhld: torch.Tensor) -> torch.Tensor:
        if _HAS_F_SDPA:
            if _SDPA_SUPPORTS_SCALE:
                return F.scaled_dot_product_attention(
                    q_bhld, k_bhld, v_bhld, attn_mask=None, dropout_p=dropout_p, is_causal=False, scale=scale
                )
            return F.scaled_dot_product_attention(
                q_bhld, k_bhld, v_bhld, attn_mask=None, dropout_p=dropout_p, is_causal=False
            )
        attn = torch.matmul(q_bhld * scale, k_bhld.transpose(-2, -1))
        attn = F.softmax(attn, dim=-1, dtype=torch.float32).to(q_bhld.dtype)
        if dropout_p > 0.0:
            attn = F.dropout(attn, p=dropout_p, training=True)
        return torch.matmul(attn, v_bhld)

    bounds = cu_seqlens.detach().cpu().tolist()
    num_segs = len(bounds) - 1

    # Fast path: all segments have exact length == patch_size (the common case in KITTI).
    if n_total == num_segs * patch_size and all(
        (bounds[j + 1] - bounds[j]) == patch_size for j in range(num_segs)
    ):
        q_b = q.view(num_segs, patch_size, num_heads, head_dim).transpose(1, 2)
        k_b = k.view(num_segs, patch_size, num_heads, head_dim).transpose(1, 2)
        v_b = v.view(num_segs, patch_size, num_heads, head_dim).transpose(1, 2)
        out_b = _call_sdpa(q_b, k_b, v_b)
        return out_b.transpose(1, 2).reshape(n_total, num_heads, head_dim)

    # Mixed path: group contiguous runs of length-K patches into single batched SDPA calls,
    # and run any short (< K) sample segment individually with zero padding/leakage.
    outputs = []
    idx = 0
    while idx < num_segs:
        s0, e0 = bounds[idx], bounds[idx + 1]
        seg_len = e0 - s0
        if seg_len == patch_size:
            run_end_idx = idx + 1
            while run_end_idx < num_segs and (bounds[run_end_idx + 1] - bounds[run_end_idx]) == patch_size:
                run_end_idx += 1
            s_run = bounds[idx]
            e_run = bounds[run_end_idx]
            m_run = run_end_idx - idx
            q_b = q[s_run:e_run].view(m_run, patch_size, num_heads, head_dim).transpose(1, 2)
            k_b = k[s_run:e_run].view(m_run, patch_size, num_heads, head_dim).transpose(1, 2)
            v_b = v[s_run:e_run].view(m_run, patch_size, num_heads, head_dim).transpose(1, 2)
            out_b = _call_sdpa(q_b, k_b, v_b).transpose(1, 2).reshape(e_run - s_run, num_heads, head_dim)
            outputs.append(out_b)
            idx = run_end_idx
        elif seg_len > 0:
            q_s = q[s0:e0].unsqueeze(0).transpose(1, 2)
            k_s = k[s0:e0].unsqueeze(0).transpose(1, 2)
            v_s = v[s0:e0].unsqueeze(0).transpose(1, 2)
            out_s = _call_sdpa(q_s, k_s, v_s).transpose(1, 2).reshape(seg_len, num_heads, head_dim)
            outputs.append(out_s)
            idx += 1
        else:
            idx += 1

    return torch.cat(outputs, dim=0) if outputs else q.new_zeros((n_total, num_heads, head_dim))


class PointROPEAttention(PointModule):
    """Ported `PointROPEAttention` from `prs-eth/LitePT/litept/model.py`."""

    def __init__(
        self,
        channels: int,
        num_heads: int,
        patch_size: int,
        rope_freq: float = 100.0,
        qkv_bias: bool = True,
        qk_scale: Optional[float] = None,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        order_index: int = 0,
        attn_backend: str = "auto",
    ):
        super().__init__()
        assert channels % num_heads == 0
        head_dim = channels // num_heads
        assert head_dim % 6 == 0, f"PointROPE requires head_dim % 6 == 0, got head_dim={head_dim}"

        self.channels = int(channels)
        self.num_heads = int(num_heads)
        self.head_dim = head_dim
        self.scale = float(qk_scale or (head_dim ** -0.5))
        self.order_index = int(order_index)
        self.patch_size = int(patch_size)
        self.attn_drop = float(attn_drop)
        if attn_backend not in ("auto", "flash_attn", "sdpa"):
            raise ValueError(f"Unsupported attn_backend={attn_backend}")
        self.attn_backend = attn_backend

        self.qkv = nn.Linear(channels, channels * 3, bias=qkv_bias)
        self.proj = nn.Linear(channels, channels)
        self.proj_drop = nn.Dropout(proj_drop)
        self.softmax = nn.Softmax(dim=-1)
        self.rope = PointROPE(freq=rope_freq)

    def _use_flash_attn(self, tensor: torch.Tensor) -> bool:
        if self.attn_backend == "sdpa":
            return False
        if self.attn_backend == "flash_attn":
            if not (HAS_FLASH_ATTN and tensor.is_cuda):
                raise RuntimeError("attn_backend='flash_attn' requested, but flash_attn/CUDA is unavailable")
            return True
        return bool(HAS_FLASH_ATTN and tensor.is_cuda)

    def forward(self, point: Point) -> Point:
        if point.feat.shape[0] == 0:
            return point

        H = self.num_heads
        C = self.channels
        D = self.head_dim

        pad, unpad, cu_seqlens = point.get_padding_and_inverse(self.patch_size)
        order = point.serialized_order[self.order_index][pad]
        inverse = unpad[point.serialized_inverse[self.order_index]]

        qkv = self.qkv(point.feat)[order]  # [N_pad, 3*C]
        pos = point.grid_coord[order].reshape(-1, 3).unsqueeze(0)  # [1, N_pad, 3]
        max_coord_hint = point.get("max_grid_coord_bound", None)

        drop_p = self.attn_drop if self.training else 0.0

        if self._use_flash_attn(qkv):
            q, k, v = qkv.half().chunk(3, dim=-1)
            q = q.reshape(-1, H, D).transpose(0, 1)[None]
            k = k.reshape(-1, H, D).transpose(0, 1)[None]
            q = self.rope(q.float(), pos, max_seqlen=max_coord_hint).to(q.dtype)
            k = self.rope(k.float(), pos, max_seqlen=max_coord_hint).to(k.dtype)
            qkv_rotated = torch.stack(
                [
                    q.squeeze(0).transpose(0, 1),
                    k.squeeze(0).transpose(0, 1),
                    v.reshape(-1, H, D),
                ],
                dim=1,
            )
            feat = _flash_attn_mod.flash_attn_varlen_qkvpacked_func(
                qkv_rotated,
                cu_seqlens,
                max_seqlen=self.patch_size,
                dropout_p=drop_p,
                softmax_scale=self.scale,
            ).reshape(-1, C)
            feat = feat.to(qkv.dtype)
        else:
            q, k, v = qkv.chunk(3, dim=-1)
            q_rope_in = q.reshape(-1, H, D).transpose(0, 1)[None]  # [1, H, N_pad, D]
            k_rope_in = k.reshape(-1, H, D).transpose(0, 1)[None]  # [1, H, N_pad, D]
            q_rot = self.rope(q_rope_in.float(), pos, max_seqlen=max_coord_hint).to(qkv.dtype)
            k_rot = self.rope(k_rope_in.float(), pos, max_seqlen=max_coord_hint).to(qkv.dtype)
            q_nhd = q_rot.squeeze(0).transpose(0, 1).contiguous()
            k_nhd = k_rot.squeeze(0).transpose(0, 1).contiguous()
            v_nhd = v.reshape(-1, H, D).contiguous()
            feat = segmented_sdpa_varlen(
                q_nhd,
                k_nhd,
                v_nhd,
                cu_seqlens=cu_seqlens,
                patch_size=self.patch_size,
                scale=self.scale,
                dropout_p=drop_p,
            ).reshape(-1, C)

        feat = feat[inverse]
        feat = self.proj(feat)
        feat = self.proj_drop(feat)
        point.feat = feat
        return point


class MLP(nn.Module):
    def __init__(
        self,
        in_channels: int,
        hidden_channels: Optional[int] = None,
        out_channels: Optional[int] = None,
        act_layer=nn.GELU,
        drop: float = 0.0,
    ):
        super().__init__()
        out_channels = out_channels or in_channels
        hidden_channels = hidden_channels or in_channels
        self.fc1 = nn.Linear(in_channels, hidden_channels)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_channels, out_channels)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class Block(PointModule):
    """Ported `Block` from `prs-eth/LitePT/litept/model.py`."""

    def __init__(
        self,
        channels: int,
        num_heads: int,
        patch_size: int = 48,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        qk_scale: Optional[float] = None,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        drop_path: float = 0.0,
        norm_layer=nn.LayerNorm,
        act_layer=nn.GELU,
        pre_norm: bool = True,
        order_index: int = 0,
        cpe_indice_key: Optional[str] = None,
        enable_conv: bool = False,
        enable_attn: bool = True,
        rope_freq: float = 100.0,
        attn_backend: str = "auto",
    ):
        super().__init__()
        self.channels = int(channels)
        self.pre_norm = bool(pre_norm)
        self.enable_conv = bool(enable_conv)
        self.enable_attn = bool(enable_attn)

        if self.enable_conv:
            self.conv = PointSequential(
                spconv.SubMConv3d(
                    channels,
                    channels,
                    kernel_size=3,
                    padding=1,
                    bias=True,
                    indice_key=cpe_indice_key,
                ),
                nn.Linear(channels, channels),
                norm_layer(channels),
            )
        else:
            self.norm0 = PointSequential(norm_layer(channels))

        if self.enable_attn:
            self.norm1 = PointSequential(norm_layer(channels))
            self.attn = PointROPEAttention(
                channels=channels,
                patch_size=patch_size,
                rope_freq=rope_freq,
                num_heads=num_heads,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                attn_drop=attn_drop,
                proj_drop=proj_drop,
                order_index=order_index,
                attn_backend=attn_backend,
            )
            self.norm2 = PointSequential(norm_layer(channels))
            self.mlp = PointSequential(
                MLP(
                    in_channels=channels,
                    hidden_channels=int(channels * mlp_ratio),
                    out_channels=channels,
                    act_layer=act_layer,
                    drop=proj_drop,
                )
            )
            self.drop_path = PointSequential(
                DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
            )

    def forward(self, point: Point) -> Point:
        if point.feat.shape[0] == 0:
            return point

        if self.enable_conv:
            shortcut = point.feat
            point = self.conv(point)
            point.feat = shortcut + point.feat
        else:
            point = self.norm0(point)

        if self.enable_attn:
            shortcut = point.feat
            if self.pre_norm:
                point = self.norm1(point)
            point = self.drop_path(self.attn(point))
            point.feat = shortcut + point.feat
            if not self.pre_norm:
                point = self.norm1(point)

            shortcut = point.feat
            if self.pre_norm:
                point = self.norm2(point)
            point = self.drop_path(self.mlp(point))
            point.feat = shortcut + point.feat
            if not self.pre_norm:
                point = self.norm2(point)

        point.sparse_conv_feat = replace_feature(point.sparse_conv_feat, point.feat)
        return point


class LitePTStageAdapter(nn.Module):
    """Adapts a `spconv.SparseConvTensor` stage through shared 64->96->64 projections + LitePT Block(s).

    - Converts `spconv` indices `[b, z, y, x]` to LitePT `grid_coord` `[x, y, z]`.
    - Builds `Point` with exact `batch`, `offset`, `grid_coord`, `feat`, and `sparse_conv_feat`.
    - Applies `Block` x `num_blocks` (`enable_conv=False, enable_attn=True`).
    - Restores exact original voxel row order and writes `x_in.features + out_proj(point.feat)`
      back into the original `spconv.SparseConvTensor` shell via `replace_feature` (preserving
      `indices`, `spatial_shape`, `batch_size`, and `indice_dict`).
    """

    def __init__(
        self,
        in_channels: int = 64,
        attn_channels: int = 96,
        num_blocks: int = 1,
        num_heads: int = 4,
        patch_size: int = 64,
        mlp_ratio: float = 2.0,
        rope_freq: float = 100.0,
        orders: Sequence[str] = ("z",),
        drop_path: Union[float, Sequence[float]] = 0.0,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        shuffle_orders: bool = False,
        attn_backend: str = "auto",
        stage_tag: str = "s3",
    ):
        super().__init__()
        orders_tuple = tuple(orders)
        if len(orders_tuple) == 0:
            raise ValueError("orders must be non-empty")
        self.in_channels = int(in_channels)
        self.attn_channels = int(attn_channels)
        self.num_blocks = int(num_blocks)
        self.num_heads = int(num_heads)
        self.patch_size = int(patch_size)
        self.orders = orders_tuple
        self.shuffle_orders = bool(shuffle_orders)
        self.stage_tag = str(stage_tag)

        if isinstance(drop_path, (int, float)):
            dp_rates = [float(drop_path)] * self.num_blocks
        else:
            dp_rates = [float(x) for x in drop_path]
            if len(dp_rates) != self.num_blocks:
                raise ValueError(f"drop_path length {len(dp_rates)} != num_blocks {self.num_blocks}")

        self.in_proj = nn.Linear(self.in_channels, self.attn_channels)
        self.blocks = nn.ModuleList(
            [
                Block(
                    channels=self.attn_channels,
                    num_heads=self.num_heads,
                    patch_size=self.patch_size,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    attn_drop=attn_drop,
                    proj_drop=proj_drop,
                    drop_path=dp_rates[b_idx],
                    norm_layer=nn.LayerNorm,
                    act_layer=nn.GELU,
                    pre_norm=True,
                    order_index=b_idx % len(self.orders),
                    cpe_indice_key=f"litept_{self.stage_tag}_b{b_idx}",
                    enable_conv=False,
                    enable_attn=True,
                    rope_freq=rope_freq,
                    attn_backend=attn_backend,
                )
                for b_idx in range(self.num_blocks)
            ]
        )
        self.out_proj = nn.Linear(self.attn_channels, self.in_channels)
        self.init_weights()

    def init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)

    def forward(self, sp_tensor):
        if sp_tensor.features.shape[0] == 0:
            return sp_tensor

        x_in = sp_tensor.features
        indices = sp_tensor.indices
        batch = indices[:, 0].long()
        # spconv indices are [b, z, y, x] -> LitePT grid_coord is [x, y, z]
        grid_coord = indices[:, [3, 2, 1]].int().contiguous()
        offset = batch2offset(batch, batch_size=sp_tensor.batch_size)
        max_bound = max(int(v) for v in sp_tensor.spatial_shape) if sp_tensor.spatial_shape else None

        h = self.in_proj(x_in)
        point = Point(
            feat=h,
            grid_coord=grid_coord,
            batch=batch,
            offset=offset,
            batch_size=int(sp_tensor.batch_size),
            sparse_shape=list(sp_tensor.spatial_shape),
            sparse_conv_feat=replace_feature(sp_tensor, h),
            max_grid_coord_bound=max_bound,
        )
        # Evaluation strictly uses fixed ordering (`shuffle_orders=False`).
        do_shuffle = bool(self.training and self.shuffle_orders)
        point.serialization(order=self.orders, shuffle_orders=do_shuffle)

        for blk in self.blocks:
            point = blk(point)

        out_feat = x_in + self.out_proj(point.feat)
        # Write back into original spconv shell so indices, row order, spatial_shape,
        # batch_size, and indice_dict (for inverse convs) are 100% preserved.
        return replace_feature(sp_tensor, out_feat)
