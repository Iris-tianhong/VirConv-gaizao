"""Exact-math pure-PyTorch sparse conv & ops fallback ONLY for local uncompiled dev testing.

NEVER activated during formal training unless `--allow-local-fallback` is explicitly passed.
Unlike simple center-only stubs, `SubMConv3d`, `SparseConv3d`, `SparseInverseConv3d`, and
`SubMConv2d` here perform exact multi-offset active-site coordinate matching and cache
`(dst_idx, src_idx, k_offset)` in `indice_dict[indice_key]` so every single kernel weight
across 3^3, 5^3, and 7^3 sparse kernels receives exact forward accumulations and backward
gradients on local Windows CUDA / CPU.
"""

from collections import OrderedDict
import math
import sys
import types
from typing import Dict, List, Optional, Tuple


def install_exact_local_fallback() -> Dict[str, str]:
    """Install exact PyTorch fallbacks ONLY for missing native C++/CUDA extensions."""
    import numpy as np
    import torch
    import torch.nn as nn

    installed: Dict[str, str] = {}

    # 1. Optional lightweight Python packages if missing on minimal dev envs
    try:
        import numba  # noqa: F401
        import numba.cuda  # noqa: F401
        has_real_numba_cuda = True
    except Exception:
        has_real_numba_cuda = False
        try:
            import numba  # noqa: F401
        except ImportError:
            stub = types.ModuleType("numba")
            stub.jit = lambda *a, **kw: (a[0] if a and callable(a[0]) else (lambda f: f))
            stub.njit = stub.jit
            stub.prange = range
            stub.float32 = "float32"
            stub.int32 = "int32"
            stub.int64 = "int64"
            cuda_stub = types.ModuleType("numba.cuda")
            cuda_stub.jit = lambda *a, **kw: (a[0] if a and callable(a[0]) else (lambda f: f))
            stub.cuda = cuda_stub
            sys.modules["numba"] = stub
            sys.modules["numba.cuda"] = cuda_stub
            installed["numba"] = "python_stub"

    try:
        import skimage  # noqa: F401
        import skimage.io  # noqa: F401
    except ImportError:
        import cv2

        sk_mod = types.ModuleType("skimage")
        io_mod = types.ModuleType("skimage.io")

        def _imread(path):
            bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if bgr is None:
                raise FileNotFoundError(str(path))
            return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        io_mod.imread = _imread
        tr_mod = types.ModuleType("skimage.transform")
        sk_mod.io = io_mod
        sk_mod.transform = tr_mod
        sys.modules["skimage"] = sk_mod
        sys.modules["skimage.io"] = io_mod
        sys.modules["skimage.transform"] = tr_mod
        installed["skimage"] = "cv2_fallback"

    try:
        import prefetch_generator  # noqa: F401
    except ImportError:
        pg_mod = types.ModuleType("prefetch_generator")
        pg_mod.BackgroundGenerator = lambda it: it
        sys.modules["prefetch_generator"] = pg_mod
        installed["prefetch_generator"] = "passthrough"

    try:
        import easydict  # noqa: F401
    except ImportError:
        ed_mod = types.ModuleType("easydict")

        class EasyDict(dict):
            def __init__(self, d=None, **kwargs):
                super().__init__()
                if d:
                    for k, v in d.items():
                        self[k] = self._wrap(v)
                for k, v in kwargs.items():
                    self[k] = self._wrap(v)

            @classmethod
            def _wrap(cls, v):
                if isinstance(v, dict) and not isinstance(v, cls):
                    return cls(v)
                if isinstance(v, list):
                    return [cls._wrap(x) for x in v]
                return v

            def __getattr__(self, k):
                try:
                    return self[k]
                except KeyError as exc:
                    raise AttributeError(k) from exc

            def __setattr__(self, k, v):
                self[k] = self._wrap(v)

            def __setitem__(self, k, v):
                super().__setitem__(k, self._wrap(v))

            def update(self, d=None, **kwargs):
                if d:
                    for k, v in d.items():
                        self[k] = self._wrap(v)
                for k, v in kwargs.items():
                    self[k] = self._wrap(v)

        ed_mod.EasyDict = EasyDict
        sys.modules["easydict"] = ed_mod
        installed["easydict"] = "python_easydict"

    try:
        import tensorboardX  # noqa: F401
    except ImportError:
        tb_mod = types.ModuleType("tensorboardX")

        class _DummySummaryWriter:
            def __init__(self, *args, **kwargs):
                pass

            def add_scalar(self, *args, **kwargs):
                pass

            def flush(self):
                pass

            def close(self):
                pass

        tb_mod.SummaryWriter = _DummySummaryWriter
        sys.modules["tensorboardX"] = tb_mod
        installed["tensorboardX"] = "noop_writer"

    # 2. Exact active-site 3D & 2D spconv fallback if native spconv is absent
    try:
        import spconv.pytorch as _real_spconv  # noqa: F401
    except Exception:
        try:
            import spconv as _real_spconv  # noqa: F401
            assert hasattr(_real_spconv, "SparseConvTensor")
        except Exception:
            sp_mod = types.ModuleType("spconv")
            sp_pt_mod = types.ModuleType("spconv.pytorch")
            sp_conv_mod = types.ModuleType("spconv.conv")
            sp_modules_mod = types.ModuleType("spconv.modules")
            sp_utils_mod = types.ModuleType("spconv.utils")

            class SparseConvTensor:
                def __init__(self, features, indices, spatial_shape, batch_size, indice_dict=None):
                    self.features = features
                    self.indices = indices
                    self.spatial_shape = [int(x) for x in spatial_shape]
                    self.batch_size = int(batch_size)
                    self.indice_dict = dict(indice_dict) if indice_dict is not None else {}

                def replace_feature(self, new_features):
                    return SparseConvTensor(
                        new_features,
                        self.indices,
                        self.spatial_shape,
                        self.batch_size,
                        indice_dict=self.indice_dict,
                    )

                def dense(self, channels_first: bool = True):
                    device = self.features.device
                    dtype = self.features.dtype
                    c = self.features.shape[1]
                    ndim = len(self.spatial_shape)
                    out_spatial = torch.zeros(
                        (self.batch_size, *self.spatial_shape, c), device=device, dtype=dtype
                    )
                    if self.indices.shape[0] > 0:
                        idx = self.indices.long()
                        b = idx[:, 0].clamp(0, max(self.batch_size - 1, 0))
                        if ndim == 3:
                            d, h, w = self.spatial_shape
                            z = idx[:, 1].clamp(0, max(d - 1, 0))
                            y = idx[:, 2].clamp(0, max(h - 1, 0))
                            x = idx[:, 3].clamp(0, max(w - 1, 0))
                            flat = (((b * d + z) * h + y) * w + x)
                        else:
                            h, w = self.spatial_shape
                            u = idx[:, 1].clamp(0, max(h - 1, 0))
                            v = idx[:, 2].clamp(0, max(w - 1, 0))
                            flat = ((b * h + u) * w + v)
                        out_spatial.view(-1, c).index_add_(0, flat, self.features)
                    if not channels_first:
                        return out_spatial
                    if ndim == 3:
                        return out_spatial.permute(0, 4, 1, 2, 3).contiguous()
                    return out_spatial.permute(0, 3, 1, 2).contiguous()

            class SparseModule(nn.Module):
                pass

            def _is_spconv_module(module: nn.Module) -> bool:
                return isinstance(module, SparseModule)

            def _tuple_nd(val, ndim: int) -> Tuple[int, ...]:
                if isinstance(val, int):
                    return tuple([int(val)] * ndim)
                t = tuple(int(v) for v in val)
                assert len(t) == ndim
                return t

            def _pack_keys(indices: torch.Tensor, spatial_shape: List[int]) -> torch.Tensor:
                idx = indices.long()
                key = idx[:, 0]
                for dim_i, size_i in enumerate(spatial_shape):
                    key = key * int(size_i) + idx[:, dim_i + 1]
                return key

            def _build_subm_pairs(
                indices: torch.Tensor,
                spatial_shape: List[int],
                ks: Tuple[int, ...],
                pad: Tuple[int, ...],
            ) -> Dict[Tuple[int, ...], Tuple[torch.Tensor, torch.Tensor]]:
                n = indices.shape[0]
                if n == 0:
                    return {}
                ndim = len(spatial_shape)
                # Note: in NRConvBlock 2D projection, multiple 3D voxels can project to the SAME
                # 2D (b, u, v) pixel! Deduplicate unique keys while mapping all rows sharing a key.
                keys = _pack_keys(indices, spatial_shape)
                sorted_keys, sort_perm = torch.sort(keys, stable=True)
                has_dups = (n > 1) and bool((sorted_keys[1:] == sorted_keys[:-1]).any().item())

                idx_long = indices.long()
                b_col = idx_long[:, 0]
                coords = [idx_long[:, d + 1] for d in range(ndim)]

                pairs: Dict[Tuple[int, ...], Tuple[torch.Tensor, torch.Tensor]] = {}
                ranges = [range(k) for k in ks]
                if ndim == 3:
                    offsets = [(dz, dy, dx) for dz in ranges[0] for dy in ranges[1] for dx in ranges[2]]
                else:
                    offsets = [(du, dv) for du in ranges[0] for dv in ranges[1]]

                if not has_dups:
                    coords_nd = torch.stack(coords, dim=1)  # [N, ndim]
                    pad_t = torch.tensor(pad, dtype=torch.long, device=indices.device)
                    shape_t = torch.tensor(spatial_shape, dtype=torch.long, device=indices.device)
                    chunk_sz = 64
                    for os0 in range(0, len(offsets), chunk_sz):
                        off_slice = offsets[os0 : os0 + chunk_sz]
                        c_off = len(off_slice)
                        off_t = torch.tensor(off_slice, dtype=torch.long, device=indices.device)  # [C_off, ndim]
                        in_c = coords_nd.unsqueeze(0) + (off_t.unsqueeze(1) - pad_t.view(1, 1, ndim))
                        valid = ((in_c >= 0) & (in_c < shape_t.view(1, 1, ndim))).all(dim=-1)
                        oi, dst_rows = torch.nonzero(valid, as_tuple=True)
                        if oi.numel() == 0:
                            continue
                        q_key = b_col[dst_rows]
                        for d in range(ndim):
                            q_key = q_key * int(spatial_shape[d]) + in_c[oi, dst_rows, d]
                        pos = torch.searchsorted(sorted_keys, q_key)
                        hit = (pos < n) & (sorted_keys[pos.clamp(max=n - 1)] == q_key)
                        if not bool(hit.any().item()):
                            continue
                        oi_hit = oi[hit]
                        dst_hit = dst_rows[hit]
                        src_hit = sort_perm[pos[hit]]
                        cnts = torch.bincount(oi_hit, minlength=c_off).cpu().tolist()
                        cur = 0
                        for local_i, cnt in enumerate(cnts):
                            if cnt > 0:
                                pairs[off_slice[local_i]] = (dst_hit[cur : cur + cnt], src_hit[cur : cur + cnt])
                                cur += cnt
                    return pairs

                for off in offsets:
                    # For output at coord `c_out`, input neighbor at kernel offset `off` is `c_in = c_out + off - pad`
                    in_coords = [coords[d] + off[d] - pad[d] for d in range(ndim)]
                    valid = torch.ones((n,), dtype=torch.bool, device=indices.device)
                    for d in range(ndim):
                        valid = valid & (in_coords[d] >= 0) & (in_coords[d] < int(spatial_shape[d]))
                    if not bool(valid.any().item()):
                        continue
                    dst_rows = torch.nonzero(valid, as_tuple=False).squeeze(-1)
                    q_key = b_col[dst_rows]
                    for d in range(ndim):
                        q_key = q_key * int(spatial_shape[d]) + in_coords[d][dst_rows]

                    left = torch.searchsorted(sorted_keys, q_key, right=False)
                    right = torch.searchsorted(sorted_keys, q_key, right=True)
                    counts = right - left
                    hit_mask = counts > 0
                    if not bool(hit_mask.any().item()):
                        continue

                    if bool((counts[hit_mask] == 1).all().item()):
                        dst_hit = dst_rows[hit_mask]
                        src_hit = sort_perm[left[hit_mask]]
                    else:
                        # Handle duplicate active coordinates (e.g. 2D UV projection collisions)
                        dst_valid = dst_rows[hit_mask]
                        left_valid = left[hit_mask]
                        cnt_valid = counts[hit_mask]
                        dst_hit = torch.repeat_interleave(dst_valid, cnt_valid)
                        rel = torch.arange(cnt_valid.sum().item(), device=indices.device) - torch.repeat_interleave(
                            torch.cumsum(cnt_valid, dim=0) - cnt_valid, cnt_valid
                        )
                        src_pos = torch.repeat_interleave(left_valid, cnt_valid) + rel
                        src_hit = sort_perm[src_pos]
                    pairs[off] = (dst_hit, src_hit)
                return pairs

            def _build_spconv_down_pairs(
                in_indices: torch.Tensor,
                in_shape: List[int],
                ks: Tuple[int, ...],
                stride: Tuple[int, ...],
                pad: Tuple[int, ...],
            ) -> Tuple[torch.Tensor, List[int], Dict[Tuple[int, ...], Tuple[torch.Tensor, torch.Tensor]]]:
                ndim = len(in_shape)
                out_shape = [
                    (int(in_shape[d]) + 2 * pad[d] - ks[d]) // stride[d] + 1 for d in range(ndim)
                ]
                n_in = in_indices.shape[0]
                if n_in == 0:
                    return in_indices.clone(), out_shape, {}

                idx_long = in_indices.long()
                b_col = idx_long[:, 0]
                in_coords = [idx_long[:, d + 1] for d in range(ndim)]

                ranges = [range(k) for k in ks]
                if ndim == 3:
                    offsets = [(dz, dy, dx) for dz in ranges[0] for dy in ranges[1] for dx in ranges[2]]
                else:
                    offsets = [(du, dv) for du in ranges[0] for dv in ranges[1]]

                all_out_coords = []
                per_off_raw: List[Tuple[Tuple[int, ...], torch.Tensor, torch.Tensor]] = []

                for off in offsets:
                    # `c_in + pad - off = c_out * stride`
                    numer = [in_coords[d] + pad[d] - off[d] for d in range(ndim)]
                    valid = torch.ones((n_in,), dtype=torch.bool, device=in_indices.device)
                    out_c = []
                    for d in range(ndim):
                        div_ok = (numer[d] >= 0) & ((numer[d] % stride[d]) == 0)
                        c_d = torch.div(numer[d], stride[d], rounding_mode="floor")
                        in_b = (c_d >= 0) & (c_d < out_shape[d])
                        valid = valid & div_ok & in_b
                        out_c.append(c_d)
                    if not bool(valid.any().item()):
                        continue
                    src_rows = torch.nonzero(valid, as_tuple=False).squeeze(-1)
                    cand_coords = torch.stack([b_col[src_rows]] + [out_c[d][src_rows] for d in range(ndim)], dim=1)
                    all_out_coords.append(cand_coords)
                    per_off_raw.append((off, src_rows, cand_coords))

                if not all_out_coords:
                    empty_idx = in_indices.new_zeros((0, ndim + 1))
                    return empty_idx, out_shape, {}

                cat_coords = torch.cat(all_out_coords, dim=0)
                cat_keys = _pack_keys(cat_coords, out_shape)
                unique_keys, inverse = torch.unique(cat_keys, sorted=True, return_inverse=True)

                # Recover unique output coordinates
                first_pos = torch.zeros_like(unique_keys, dtype=torch.long)
                # Assign in reverse so earliest occurrence wins deterministically
                rev_arange = torch.arange(cat_keys.shape[0] - 1, -1, -1, device=in_indices.device)
                first_pos.scatter_(0, inverse.flip(0), rev_arange)
                out_indices = cat_coords[first_pos].int()

                pairs: Dict[Tuple[int, ...], Tuple[torch.Tensor, torch.Tensor]] = {}
                cursor = 0
                for off, src_rows, cand_coords in per_off_raw:
                    m = cand_coords.shape[0]
                    dst_rows = inverse[cursor : cursor + m]
                    cursor += m
                    pairs[off] = (dst_rows, src_rows)

                return out_indices, out_shape, pairs

            class _SparseConvFunction(torch.autograd.Function):
                @staticmethod
                def forward(ctx, feat_in, weight, bias, out_n: int, pairs, inverse_mode: bool):
                    out_f = feat_in.new_zeros((out_n, weight.shape[-1]))
                    for off, (idx_a, idx_b) in pairs.items():
                        if idx_a.numel() == 0:
                            continue
                        w_off = weight[off]  # [in_c, out_c]
                        if inverse_mode:
                            # pairs stores (down_dst, up_src): output is at up_src, input is at down_dst
                            out_f.index_add_(0, idx_b, feat_in[idx_a] @ w_off)
                        else:
                            out_f.index_add_(0, idx_a, feat_in[idx_b] @ w_off)
                    if bias is not None:
                        out_f = out_f + bias
                    ctx.save_for_backward(feat_in, weight)
                    ctx.has_bias = bias is not None
                    ctx.pairs = pairs
                    ctx.inverse_mode = inverse_mode
                    return out_f

                @staticmethod
                def backward(ctx, grad_out):
                    feat_in, weight = ctx.saved_tensors
                    pairs = ctx.pairs
                    inverse_mode = ctx.inverse_mode
                    grad_feat = torch.zeros_like(feat_in) if ctx.needs_input_grad[0] else None
                    grad_weight = torch.zeros_like(weight) if ctx.needs_input_grad[1] else None
                    grad_bias = grad_out.sum(dim=0) if (ctx.has_bias and ctx.needs_input_grad[2]) else None

                    for off, (idx_a, idx_b) in pairs.items():
                        if idx_a.numel() == 0:
                            continue
                        if inverse_mode:
                            src_rows, dst_rows = idx_a, idx_b
                        else:
                            dst_rows, src_rows = idx_a, idx_b
                        g_dst = grad_out[dst_rows]
                        if grad_feat is not None:
                            grad_feat.index_add_(0, src_rows, g_dst @ weight[off].t())
                        if grad_weight is not None:
                            grad_weight[off].add_(feat_in[src_rows].t() @ g_dst)
                    return grad_feat, grad_weight, grad_bias, None, None, None

            class SparseConvolution(SparseModule):
                def __init__(
                    self,
                    ndim: int,
                    in_channels: int,
                    out_channels: int,
                    kernel_size=3,
                    stride=1,
                    padding=0,
                    bias: bool = False,
                    indice_key: Optional[str] = None,
                    subm: bool = False,
                    inverse: bool = False,
                ):
                    super().__init__()
                    self.ndim = int(ndim)
                    self.in_channels = int(in_channels)
                    self.out_channels = int(out_channels)
                    self.ks = _tuple_nd(kernel_size, self.ndim)
                    self.stride = (1,) * self.ndim if subm else _tuple_nd(stride, self.ndim)
                    if subm and padding == 0 and any(k > 1 for k in self.ks):
                        self.padding = tuple(k // 2 for k in self.ks)
                    else:
                        self.padding = _tuple_nd(padding, self.ndim)
                    self.indice_key = indice_key
                    self.subm = bool(subm)
                    self.inverse = bool(inverse)

                    # KKKIO layout (*ks, in_c, out_c) matching OpenPCDet spconv convention
                    w = torch.empty(*self.ks, self.in_channels, self.out_channels)
                    fan_in = self.in_channels * math.prod(self.ks)
                    bound = 1.0 / math.sqrt(max(fan_in, 1))
                    nn.init.uniform_(w, -bound, bound)
                    self.weight = nn.Parameter(w)
                    if bias:
                        b = torch.empty(self.out_channels)
                        nn.init.uniform_(b, -bound, bound)
                        self.bias = nn.Parameter(b)
                    else:
                        self.register_parameter("bias", None)

                def forward(self, sp_t: SparseConvTensor) -> SparseConvTensor:
                    feat_in = sp_t.features
                    device = feat_in.device
                    dtype = feat_in.dtype

                    # Fast 1x1x1 path
                    if all(k == 1 for k in self.ks) and all(s == 1 for s in self.stride) and not self.inverse:
                        w_mat = self.weight.reshape(self.in_channels, self.out_channels)
                        out_f = feat_in @ w_mat
                        if self.bias is not None:
                            out_f = out_f + self.bias
                        return sp_t.replace_feature(out_f)

                    cache_key = None
                    if self.indice_key is not None:
                        if self.subm:
                            cache_key = ("subm", self.indice_key, self.ks, self.padding)
                        else:
                            cache_key = ("spconv", self.indice_key)

                    if self.subm:
                        if cache_key is not None and cache_key in sp_t.indice_dict:
                            pairs = sp_t.indice_dict[cache_key]
                        else:
                            pairs = _build_subm_pairs(sp_t.indices, sp_t.spatial_shape, self.ks, self.padding)
                            if cache_key is not None:
                                sp_t.indice_dict[cache_key] = pairs
                        out_f = _SparseConvFunction.apply(feat_in, self.weight, self.bias, feat_in.shape[0], pairs, False)
                        return sp_t.replace_feature(out_f)

                    if self.inverse:
                        if cache_key is None or cache_key not in sp_t.indice_dict:
                            raise KeyError(
                                f"SparseInverseConv missing cached indice_key={self.indice_key!r} in indice_dict"
                            )
                        saved = sp_t.indice_dict[cache_key]
                        if saved["ks"] != self.ks:
                            raise ValueError(
                                f"SparseInverseConv kernel mismatch on key {self.indice_key}: {self.ks} vs {saved['ks']}"
                            )
                        orig_indices = saved["in_indices"]
                        orig_shape = saved["in_shape"]
                        pairs = saved["pairs"]
                        out_f = _SparseConvFunction.apply(
                            feat_in, self.weight, self.bias, orig_indices.shape[0], pairs, True
                        )
                        return SparseConvTensor(
                            out_f, orig_indices, orig_shape, sp_t.batch_size, indice_dict=sp_t.indice_dict
                        )

                    # Regular strided SparseConv
                    out_indices, out_shape, pairs = _build_spconv_down_pairs(
                        sp_t.indices, sp_t.spatial_shape, self.ks, self.stride, self.padding
                    )
                    new_indice_dict = dict(sp_t.indice_dict)
                    if cache_key is not None:
                        new_indice_dict[cache_key] = {
                            "in_indices": sp_t.indices,
                            "in_shape": list(sp_t.spatial_shape),
                            "out_indices": out_indices,
                            "out_shape": out_shape,
                            "ks": self.ks,
                            "pairs": pairs,
                        }
                    out_f = _SparseConvFunction.apply(
                        feat_in, self.weight, self.bias, out_indices.shape[0], pairs, False
                    )
                    return SparseConvTensor(
                        out_f, out_indices, out_shape, sp_t.batch_size, indice_dict=new_indice_dict
                    )

            class SubMConv3d(SparseConvolution):
                def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=False, indice_key=None, **kw):
                    super().__init__(3, in_channels, out_channels, kernel_size, stride=1, padding=padding, bias=bias, indice_key=indice_key, subm=True)

            class SparseConv3d(SparseConvolution):
                def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=False, indice_key=None, **kw):
                    super().__init__(3, in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias, indice_key=indice_key, subm=False, inverse=False)

            class SparseInverseConv3d(SparseConvolution):
                def __init__(self, in_channels, out_channels, kernel_size, indice_key=None, bias=False, **kw):
                    super().__init__(3, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=bias, indice_key=indice_key, subm=False, inverse=True)

            class SubMConv2d(SparseConvolution):
                def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=False, indice_key=None, **kw):
                    super().__init__(2, in_channels, out_channels, kernel_size, stride=1, padding=padding, bias=bias, indice_key=indice_key, subm=True)

            class SparseConv2d(SparseConvolution):
                def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=False, indice_key=None, **kw):
                    super().__init__(2, in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias, indice_key=indice_key, subm=False, inverse=False)

            class SparseInverseConv2d(SparseConvolution):
                def __init__(self, in_channels, out_channels, kernel_size, indice_key=None, bias=False, **kw):
                    super().__init__(2, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=bias, indice_key=indice_key, subm=False, inverse=True)

            class SparseSequential(SparseModule):
                def __init__(self, *args, **kwargs):
                    super().__init__()
                    if len(args) == 1 and isinstance(args[0], dict):
                        for k, m in args[0].items():
                            self.add_module(k, m)
                    else:
                        for idx, m in enumerate(args):
                            self.add_module(str(idx), m)
                    for k, m in kwargs.items():
                        self.add_module(k, m)

                def add(self, module, name=None):
                    if name is None:
                        name = str(len(self._modules))
                    self.add_module(name, module)

                def __len__(self):
                    return len(self._modules)

                def __iter__(self):
                    return iter(self._modules.values())

                def __getitem__(self, idx):
                    if isinstance(idx, slice):
                        return self.__class__(OrderedDict(list(self._modules.items())[idx]))
                    if isinstance(idx, str):
                        return self._modules[idx]
                    keys = list(self._modules.keys())
                    return self._modules[keys[idx]]

                def forward(self, x):
                    for module in self._modules.values():
                        if isinstance(x, SparseConvTensor) and not isinstance(module, SparseModule):
                            if x.features.shape[0] > 0:
                                x = x.replace_feature(module(x.features))
                        else:
                            x = module(x)
                    return x

            class _VoxelGeneratorV2:
                def __init__(self, voxel_size, point_cloud_range, max_num_points, max_voxels):
                    self.voxel_size = np.asarray(voxel_size, dtype=np.float32)
                    self.pc_range = np.asarray(point_cloud_range, dtype=np.float32)
                    self.max_num_points = int(max_num_points)
                    self.max_voxels = int(max_voxels)
                    self.grid_size = np.round(
                        (self.pc_range[3:6] - self.pc_range[0:3]) / self.voxel_size
                    ).astype(np.int32)

                def generate(self, points):
                    c = points.shape[1]
                    if len(points) == 0:
                        return (
                            np.zeros((0, self.max_num_points, c), dtype=np.float32),
                            np.zeros((0, 3), dtype=np.int32),
                            np.zeros((0,), dtype=np.int32),
                        )
                    ijk = np.floor((points[:, :3] - self.pc_range[:3]) / self.voxel_size).astype(np.int32)
                    valid = np.all((ijk >= 0) & (ijk < self.grid_size), axis=1)
                    pts = points[valid]
                    ijk = ijk[valid]
                    if len(pts) == 0:
                        return (
                            np.zeros((0, self.max_num_points, c), dtype=np.float32),
                            np.zeros((0, 3), dtype=np.int32),
                            np.zeros((0,), dtype=np.int32),
                        )
                    zyx = ijk[:, [2, 1, 0]]
                    keys = (
                        zyx[:, 0].astype(np.int64) * self.grid_size[1] + zyx[:, 1]
                    ) * self.grid_size[0] + zyx[:, 2]
                    _, first_idx, inv = np.unique(keys, return_index=True, return_inverse=True)
                    order = np.argsort(first_idx)[: self.max_voxels]
                    remap = np.full(len(first_idx), -1, dtype=np.int32)
                    remap[order] = np.arange(len(order), dtype=np.int32)
                    num_v = len(order)
                    voxels = np.zeros((num_v, self.max_num_points, c), dtype=np.float32)
                    coords = zyx[first_idx[order]].astype(np.int32)
                    counts = np.zeros((num_v,), dtype=np.int32)
                    # Vectorized assignment for speed on large point clouds
                    mapped_v = remap[inv]
                    keep_pt = mapped_v >= 0
                    pts_k = pts[keep_pt]
                    vid_k = mapped_v[keep_pt]
                    sort_v = np.argsort(vid_k, kind="mergesort")
                    vid_s = vid_k[sort_v]
                    pts_s = pts_k[sort_v]
                    if len(vid_s) > 0:
                        _, seg_starts, seg_cnts = np.unique(vid_s, return_index=True, return_counts=True)
                        rank_in_seg = np.arange(len(vid_s)) - np.repeat(seg_starts, seg_cnts)
                        under_cap = rank_in_seg < self.max_num_points
                        voxels[vid_s[under_cap], rank_in_seg[under_cap]] = pts_s[under_cap]
                        counts[vid_s[seg_starts]] = np.minimum(seg_cnts, self.max_num_points)
                    return voxels, coords, counts

            sp_conv_mod.SparseConvolution = SparseConvolution
            sp_modules_mod.is_spconv_module = _is_spconv_module
            sp_utils_mod.VoxelGeneratorV2 = _VoxelGeneratorV2
            sp_utils_mod.VoxelGenerator = _VoxelGeneratorV2

            for target in (sp_mod, sp_pt_mod):
                target.conv = sp_conv_mod
                target.modules = sp_modules_mod
                target.utils = sp_utils_mod
                target.SparseConvTensor = SparseConvTensor
                target.SparseModule = SparseModule
                target.SparseSequential = SparseSequential
                target.SubMConv3d = SubMConv3d
                target.SparseConv3d = SparseConv3d
                target.SparseInverseConv3d = SparseInverseConv3d
                target.SubMConv2d = SubMConv2d
                target.SparseConv2d = SparseConv2d
                target.SparseInverseConv2d = SparseInverseConv2d
                target.__version__ = "2.x-exact-pytorch-fallback"

            sp_mod.pytorch = sp_pt_mod
            sys.modules["spconv"] = sp_mod
            sys.modules["spconv.pytorch"] = sp_pt_mod
            sys.modules["spconv.conv"] = sp_conv_mod
            sys.modules["spconv.modules"] = sp_modules_mod
            sys.modules["spconv.utils"] = sp_utils_mod
            installed["spconv"] = "exact_multi_offset_pytorch_fallback"

    # 3. pcdet compiled CUDA op fallbacks when `.so` / `.pyd` are absent
    # 3a. iou3d_nms_cuda
    try:
        import pcdet.ops.iou3d_nms.iou3d_nms_cuda  # noqa: F401
    except Exception:
        iou_cuda = types.ModuleType("pcdet.ops.iou3d_nms.iou3d_nms_cuda")

        def _bev_aabb_overlap(boxes_a: torch.Tensor, boxes_b: torch.Tensor) -> torch.Tensor:
            if boxes_a.shape[0] == 0 or boxes_b.shape[0] == 0:
                return boxes_a.new_zeros((boxes_a.shape[0], boxes_b.shape[0]))
            ca, sa = torch.cos(boxes_a[:, 6]).abs(), torch.sin(boxes_a[:, 6]).abs()
            cb, sb = torch.cos(boxes_b[:, 6]).abs(), torch.sin(boxes_b[:, 6]).abs()
            hxa = 0.5 * (boxes_a[:, 3] * ca + boxes_a[:, 4] * sa)
            hya = 0.5 * (boxes_a[:, 3] * sa + boxes_a[:, 4] * ca)
            hxb = 0.5 * (boxes_b[:, 3] * cb + boxes_b[:, 4] * sb)
            hyb = 0.5 * (boxes_b[:, 3] * sb + boxes_b[:, 4] * cb)

            x0 = torch.max((boxes_a[:, 0] - hxa)[:, None], (boxes_b[:, 0] - hxb)[None, :])
            x1 = torch.min((boxes_a[:, 0] + hxa)[:, None], (boxes_b[:, 0] + hxb)[None, :])
            y0 = torch.max((boxes_a[:, 1] - hya)[:, None], (boxes_b[:, 1] - hyb)[None, :])
            y1 = torch.min((boxes_a[:, 1] + hya)[:, None], (boxes_b[:, 1] + hyb)[None, :])
            return torch.clamp(x1 - x0, min=0.0) * torch.clamp(y1 - y0, min=0.0)

        def _boxes_to_corners_ccw(boxes: torch.Tensor) -> torch.Tensor:
            cx, cy = boxes[:, 0], boxes[:, 1]
            hx, hy = 0.5 * boxes[:, 3], 0.5 * boxes[:, 4]
            c, s = torch.cos(boxes[:, 6]), torch.sin(boxes[:, 6])
            lx = torch.stack([-hx, hx, hx, -hx], dim=1)
            ly = torch.stack([-hy, -hy, hy, hy], dim=1)
            wx = cx[:, None] + lx * c[:, None] - ly * s[:, None]
            wy = cy[:, None] + lx * s[:, None] + ly * c[:, None]
            return torch.stack([wx, wy], dim=-1)

        def _clip_rects_area_batch(ba: torch.Tensor, bb: torch.Tensor) -> torch.Tensor:
            """Vectorized exact Sutherland-Hodgman polygon intersection area on GPU/CPU."""
            total_k = ba.shape[0]
            if total_k == 0:
                return ba.new_zeros((0,))
            out_areas = ba.new_zeros((total_k,))
            chunk = 32768
            for s0 in range(0, total_k, chunk):
                e0 = min(s0 + chunk, total_k)
                poly = _boxes_to_corners_ccw(ba[s0:e0]).to(torch.float64)
                clip = _boxes_to_corners_ccw(bb[s0:e0]).to(torch.float64)
                k = poly.shape[0]
                n_verts = torch.full((k,), 4, dtype=torch.long, device=poly.device)
                row_idx = torch.arange(k, device=poly.device)

                for e_idx in range(4):
                    cp1 = clip[:, e_idx]
                    cp2 = clip[:, (e_idx + 1) % 4]
                    edge = cp2 - cp1
                    m_in = poly.shape[1]
                    m_out = m_in + 1

                    cand_pts_list = []
                    cand_mask_list = []
                    last_idx = (n_verts - 1).clamp(min=0)
                    for v in range(m_in):
                        active = (v < n_verts) & (n_verts > 0)
                        s_pt = poly[row_idx, last_idx] if v == 0 else poly[:, v - 1]
                        e_pt = poly[:, v]
                        d_s = edge[:, 0] * (s_pt[:, 1] - cp1[:, 1]) - edge[:, 1] * (s_pt[:, 0] - cp1[:, 0])
                        d_e = edge[:, 0] * (e_pt[:, 1] - cp1[:, 1]) - edge[:, 1] * (e_pt[:, 0] - cp1[:, 0])
                        in_s = d_s >= -1e-9
                        in_e = d_e >= -1e-9
                        denom = d_s - d_e
                        safe_denom = torch.where(denom.abs() > 1e-12, denom, torch.ones_like(denom))
                        t = torch.where(denom.abs() > 1e-12, d_s / safe_denom, torch.full_like(d_s, 0.5)).clamp(0.0, 1.0)
                        inter_pt = s_pt + t.unsqueeze(-1) * (e_pt - s_pt)

                        cand_pts_list.append(inter_pt)
                        cand_mask_list.append(active & (in_s ^ in_e))
                        cand_pts_list.append(e_pt)
                        cand_mask_list.append(active & in_e)

                    cand_pts = torch.stack(cand_pts_list, dim=1)
                    cand_mask = torch.stack(cand_mask_list, dim=1)
                    pos = torch.cumsum(cand_mask.long(), dim=1) - 1
                    next_n = cand_mask.long().sum(dim=1).clamp(max=m_out)
                    next_poly = poly.new_zeros((k, m_out, 2))
                    vk, vc = torch.nonzero(cand_mask & (pos < m_out), as_tuple=True)
                    if vk.numel() > 0:
                        next_poly[vk, pos[vk, vc]] = cand_pts[vk, vc]
                    poly = next_poly
                    n_verts = next_n

                slot_idx = torch.arange(poly.shape[1], device=poly.device)[None, :]
                pad_mask = slot_idx >= n_verts[:, None]
                poly_closed = torch.where(pad_mask.unsqueeze(-1), poly[:, 0:1, :].expand_as(poly), poly)
                px = poly_closed[:, :, 0]
                py = poly_closed[:, :, 1]
                area = 0.5 * (px * torch.roll(py, shifts=-1, dims=1) - py * torch.roll(px, shifts=-1, dims=1)).sum(dim=1).abs()
                area = torch.where(n_verts >= 3, area, torch.zeros_like(area))
                out_areas[s0:e0] = area.to(ba.dtype)
            return out_areas

        def _exact_bev_overlap(boxes_a: torch.Tensor, boxes_b: torch.Tensor) -> torch.Tensor:
            with torch.no_grad():
                aabb = _bev_aabb_overlap(boxes_a, boxes_b)
                if boxes_a.shape[0] == 0 or boxes_b.shape[0] == 0:
                    return aabb
                ia, ib = torch.nonzero(aabb > 0, as_tuple=True)
                if ia.numel() == 0:
                    return aabb
                out = torch.zeros_like(aabb)
                out[ia, ib] = _clip_rects_area_batch(boxes_a[ia], boxes_b[ib])
                return out

        def _bev_iou(boxes_a: torch.Tensor, boxes_b: torch.Tensor) -> torch.Tensor:
            with torch.no_grad():
                inter = _exact_bev_overlap(boxes_a, boxes_b)
                area_a = (boxes_a[:, 3] * boxes_a[:, 4])[:, None]
                area_b = (boxes_b[:, 3] * boxes_b[:, 4])[None, :]
                return inter / torch.clamp(area_a + area_b - inter, min=1e-6)

        def boxes_iou_bev_cpu(ba, bb, ans):
            ans.copy_(_bev_iou(ba, bb))

        def boxes_iou_bev_gpu(ba, bb, ans):
            ans.copy_(_bev_iou(ba, bb))

        def boxes_overlap_bev_gpu(ba, bb, ans):
            ans.copy_(_exact_bev_overlap(ba, bb))

        def nms_gpu(boxes, keep, thresh, eps=0.0):
            with torch.no_grad():
                n = boxes.shape[0]
                if n == 0:
                    return 0
                if n == 1:
                    keep[0] = 0
                    return 1
                ca, sa = torch.cos(boxes[:, 6]).abs(), torch.sin(boxes[:, 6]).abs()
                hx = 0.5 * (boxes[:, 3] * ca + boxes[:, 4] * sa)
                hy = 0.5 * (boxes[:, 3] * sa + boxes[:, 4] * ca)
                xmin, xmax = boxes[:, 0] - hx, boxes[:, 0] + hx
                ymin, ymax = boxes[:, 1] - hy, boxes[:, 1] + hy
                areas = (boxes[:, 3] * boxes[:, 4]).clamp(min=1e-6)

                # Collect all upper-triangular (i < j) AABB-overlapping candidate pairs in chunks
                ia_parts = []
                ib_parts = []
                col_idx = torch.arange(n, device=boxes.device, dtype=torch.long)[None, :]
                row_chunk = 2048
                for r0 in range(0, n, row_chunk):
                    r1 = min(r0 + row_chunk, n)
                    row_idx = torch.arange(r0, r1, device=boxes.device, dtype=torch.long)[:, None]
                    hit = (
                        (row_idx < col_idx)
                        & (xmin[r0:r1, None] < xmax[None, :])
                        & (xmax[r0:r1, None] > xmin[None, :])
                        & (ymin[r0:r1, None] < ymax[None, :])
                        & (ymax[r0:r1, None] > ymin[None, :])
                    )
                    ri, ci = torch.nonzero(hit, as_tuple=True)
                    if ri.numel() > 0:
                        ia_parts.append(ri + r0)
                        ib_parts.append(ci)

                if not ia_parts:
                    keep[:n] = torch.arange(n, dtype=keep.dtype, device=keep.device)
                    return n

                ia = torch.cat(ia_parts, dim=0)
                ib = torch.cat(ib_parts, dim=0)
                inter = _clip_rects_area_batch(boxes[ia], boxes[ib])
                iou = inter / torch.clamp(areas[ia] + areas[ib] - inter, min=1e-6)
                over = iou > thresh

                if not bool(over.any().item()):
                    keep[:n] = torch.arange(n, dtype=keep.dtype, device=keep.device)
                    return n

                u_list = ia[over].cpu().tolist()
                v_list = ib[over].cpu().tolist()
                adj = [[] for _ in range(n)]
                for ui, vi in zip(u_list, v_list):
                    adj[ui].append(vi)

                suppressed = bytearray(n)
                kept = []
                for i in range(n):
                    if not suppressed[i]:
                        kept.append(i)
                        for j in adj[i]:
                            suppressed[j] = 1

                keep[: len(kept)] = torch.tensor(kept, dtype=keep.dtype, device=keep.device)
                return len(kept)

        iou_cuda.boxes_iou_bev_cpu = boxes_iou_bev_cpu
        iou_cuda.boxes_iou_bev_gpu = boxes_iou_bev_gpu
        iou_cuda.boxes_overlap_bev_gpu = boxes_overlap_bev_gpu
        iou_cuda.nms_gpu = nms_gpu
        iou_cuda.nms_normal_gpu = nms_gpu
        sys.modules["pcdet.ops.iou3d_nms.iou3d_nms_cuda"] = iou_cuda
        installed["iou3d_nms_cuda"] = "exact_polygon_bev_and_3d_iou_fallback"

    if not has_real_numba_cuda:
        rot_mod = types.ModuleType("pcdet.datasets.kitti.kitti_object_eval_python.rotate_iou")

        def rotate_iou_gpu_eval(boxes, query_boxes, criterion=-1, device_id=0):
            """Exact rotated 2D box IoU matching `rotate_iou.py` (clockwise angle, criteria -1/0/1)."""
            boxes_np = np.asarray(boxes, dtype=np.float32)
            q_np = np.asarray(query_boxes, dtype=np.float32)
            n_b = boxes_np.shape[0]
            k_q = q_np.shape[0]
            if n_b == 0 or k_q == 0:
                return np.zeros((n_b, k_q), dtype=boxes.dtype)
            dev = torch.device(f"cuda:{device_id}" if torch.cuda.is_available() else "cpu")
            # Convert [cx, cy, dx, dy, clockwise_angle] -> [cx, cy, 0, dx, dy, 1, -clockwise_angle]
            ba = torch.zeros((n_b, 7), dtype=torch.float32, device=dev)
            bb = torch.zeros((k_q, 7), dtype=torch.float32, device=dev)
            ba[:, 0:2] = torch.from_numpy(boxes_np[:, 0:2]).to(dev)
            ba[:, 3:5] = torch.from_numpy(boxes_np[:, 2:4]).to(dev)
            ba[:, 5] = 1.0
            ba[:, 6] = -torch.from_numpy(boxes_np[:, 4]).to(dev)

            bb[:, 0:2] = torch.from_numpy(q_np[:, 0:2]).to(dev)
            bb[:, 3:5] = torch.from_numpy(q_np[:, 2:4]).to(dev)
            bb[:, 5] = 1.0
            bb[:, 6] = -torch.from_numpy(q_np[:, 4]).to(dev)

            from pcdet.ops.iou3d_nms import iou3d_nms_cuda as _ic

            inter = torch.zeros((n_b, k_q), dtype=torch.float32, device=dev)
            _ic.boxes_overlap_bev_gpu(ba, bb, inter)
            area_b = (ba[:, 3] * ba[:, 4])[:, None]
            area_q = (bb[:, 3] * bb[:, 4])[None, :]
            if criterion == -1:
                res = inter / torch.clamp(area_b + area_q - inter, min=1e-6)
            elif criterion == 0:
                # In rotate_iou.py: devRotateIoUEval(query_box, box, 0) divides by area1 = query_box area
                res = inter / torch.clamp(area_q, min=1e-6)
            elif criterion == 1:
                res = inter / torch.clamp(area_b, min=1e-6)
            else:
                res = inter
            return res.detach().cpu().numpy().astype(boxes.dtype)

        rot_mod.rotate_iou_gpu_eval = rotate_iou_gpu_eval
        sys.modules["pcdet.datasets.kitti.kitti_object_eval_python.rotate_iou"] = rot_mod
        installed["kitti_rotate_iou_gpu_eval"] = "exact_pytorch_polygon_fallback"

    # 3b. roiaware_pool3d_cuda
    try:
        import pcdet.ops.roiaware_pool3d.roiaware_pool3d_cuda  # noqa: F401
    except Exception:
        roiaware_cuda = types.ModuleType("pcdet.ops.roiaware_pool3d.roiaware_pool3d_cuda")

        def points_in_boxes_cpu(boxes, points, point_indices):
            for m in range(boxes.shape[0]):
                cx, cy, cz, dx, dy, dz, rz = boxes[m, :7]
                shift = points[:, :3] - torch.stack([cx, cy, cz])
                c, s = torch.cos(-rz), torch.sin(-rz)
                lx = shift[:, 0] * c - shift[:, 1] * s
                ly = shift[:, 0] * s + shift[:, 1] * c
                lz = shift[:, 2]
                inside = (lx.abs() <= dx * 0.5) & (ly.abs() <= dy * 0.5) & (lz.abs() <= dz * 0.5)
                point_indices[m] = inside.to(dtype=point_indices.dtype)

        def points_in_boxes_gpu(boxes, points, box_idxs_of_pts):
            box_idxs_of_pts.fill_(-1)
            for b in range(boxes.shape[0]):
                for m in range(boxes.shape[1]):
                    cx, cy, cz, dx, dy, dz, rz = boxes[b, m, :7]
                    if dx <= 0:
                        continue
                    shift = points[b, :, :3] - torch.stack([cx, cy, cz])
                    c, s = torch.cos(-rz), torch.sin(-rz)
                    lx = shift[:, 0] * c - shift[:, 1] * s
                    ly = shift[:, 0] * s + shift[:, 1] * c
                    lz = shift[:, 2]
                    inside = (lx.abs() <= dx * 0.5) & (ly.abs() <= dy * 0.5) & (lz.abs() <= dz * 0.5)
                    box_idxs_of_pts[b, inside] = m

        roiaware_cuda.points_in_boxes_cpu = points_in_boxes_cpu
        roiaware_cuda.points_in_boxes_gpu = points_in_boxes_gpu
        sys.modules["pcdet.ops.roiaware_pool3d.roiaware_pool3d_cuda"] = roiaware_cuda
        installed["roiaware_pool3d_cuda"] = "pytorch_3d_box_check"

    # 3c. pointnet2_stack_cuda & pointnet2_batch_cuda
    need_vq_mock = False
    for mod_name in (
        "pcdet.ops.pointnet2.pointnet2_stack.pointnet2_stack_cuda",
        "pcdet.ops.pointnet2.pointnet2_batch.pointnet2_batch_cuda",
    ):
        try:
            __import__(mod_name)
        except Exception:
            sys.modules[mod_name] = types.ModuleType(mod_name)
            installed[mod_name.split(".")[-1]] = "pytorch_voxel_query_fallback"
            need_vq_mock = True

    if need_vq_mock:
        from pcdet.ops.pointnet2.pointnet2_stack import voxel_query_utils

        class _VoxelGroupFunction(torch.autograd.Function):
            @staticmethod
            def forward(ctx, features: torch.Tensor, global_idx: torch.Tensor, in_rad_mask: torch.Tensor):
                m_total, k = global_idx.shape
                c = features.shape[1]
                idx_long = global_idx.long()
                if m_total == 0:
                    g_f = features.new_zeros((0, c, k))
                else:
                    g_f = features.index_select(0, idx_long.reshape(-1)).reshape(m_total, k, c).permute(0, 2, 1).contiguous()
                    g_f.masked_fill_(~in_rad_mask.unsqueeze(1), 0.0)
                ctx.save_for_backward(global_idx, in_rad_mask)
                ctx.num_features = features.shape[0]
                return g_f

            @staticmethod
            def backward(ctx, grad_out: torch.Tensor):
                global_idx, in_rad_mask = ctx.saved_tensors
                c = grad_out.shape[1]
                grad_features = grad_out.new_zeros((ctx.num_features, c))
                if global_idx.numel() > 0:
                    masked_g = (grad_out * in_rad_mask.unsqueeze(1).to(grad_out.dtype)).permute(0, 2, 1).reshape(-1, c)
                    grad_features.index_add_(0, global_idx.long().reshape(-1), masked_g)
                return grad_features, None, None

        def _mock_vq_forward(
            self, new_coords, xyz, xyz_batch_cnt, new_xyz, new_xyz_batch_cnt, features, voxel2point_indices
        ):
            m_total = new_xyz.shape[0]
            k = self.nsample
            with torch.no_grad():
                global_idx = torch.zeros((m_total, k), dtype=torch.int32, device=xyz.device)
                in_rad_all = torch.zeros((m_total, k), dtype=torch.bool, device=xyz.device)
                grouped_xyz = xyz.new_zeros((m_total, 3, k))
                empty_ball_mask = torch.ones((m_total,), dtype=torch.bool, device=xyz.device)

                xyz_off = 0
                q_off = 0
                for b in range(xyz_batch_cnt.shape[0]):
                    n_b = int(xyz_batch_cnt[b].item())
                    m_b = int(new_xyz_batch_cnt[b].item())
                    if n_b > 0 and m_b > 0:
                        cur_xyz = xyz[xyz_off : xyz_off + n_b]
                        cur_q = new_xyz[q_off : q_off + m_b]
                        k_eff = min(k, n_b)
                        chunk = 4096
                        for qs in range(0, m_b, chunk):
                            qe = min(qs + chunk, m_b)
                            q_sub = cur_q[qs:qe]
                            dists = torch.cdist(q_sub, cur_xyz)
                            topk_d, topk_i = torch.topk(dists, k=k_eff, dim=1, largest=False)
                            if k_eff < k:
                                topk_i = torch.cat([topk_i, topk_i[:, :1].expand(qe - qs, k - k_eff)], dim=1)
                                topk_d = torch.cat([topk_d, topk_d[:, :1].expand(qe - qs, k - k_eff)], dim=1)
                            in_rad = topk_d <= float(self.radius)
                            empty_ball_mask[q_off + qs : q_off + qe] = ~in_rad[:, 0]
                            global_idx[q_off + qs : q_off + qe] = (topk_i + xyz_off).to(torch.int32)
                            in_rad_all[q_off + qs : q_off + qe] = in_rad
                            g_x = cur_xyz.index_select(0, topk_i.reshape(-1)).reshape(qe - qs, k, 3).permute(0, 2, 1)
                            grouped_xyz[q_off + qs : q_off + qe] = torch.where(
                                in_rad.unsqueeze(1), g_x, q_sub.unsqueeze(-1).expand_as(g_x)
                            )
                    xyz_off += n_b
                    q_off += m_b

            grouped_features = _VoxelGroupFunction.apply(features, global_idx, in_rad_all)
            return grouped_features, grouped_xyz, empty_ball_mask

        voxel_query_utils.VoxelQueryAndGrouping.forward = _mock_vq_forward

    return installed
