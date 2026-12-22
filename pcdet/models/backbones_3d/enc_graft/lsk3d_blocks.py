# Copyright (c) 2024 Tuo Feng (LSK3DNet, MIT License)
# Source repository: https://github.com/FengZicai/LSK3DNet
# Reference commit: fb525f6dbc4c7782eb6406275f2f7071794e2455
# Core file: network/spvcnn.py (SparseBasicBlock)
#
# Adaptation notes for VirConv-T (spconv 2.x detection backbone):
# 1. Preserves original 1x1x1 SubMConv3d + BN shortcut (`layers_in`), two same-scale
#    large-kernel SubMConv3d layers + BN + LeakyReLU(0.1) (`layers`), post-addition
#    LeakyReLU(0.1), and BN weight=1 / bias=0 initialization.
# 2. Separates `indice_key` between the 1x1x1 shortcut (`{indice_key}_1x1`) and the
#    KxKxK large-kernel convolutions (`{indice_key}_k{k}`) with explicit symmetric
#    padding `k // 2` so spconv 2.x never aliases 1^3 and K^3 indice_pair tables.
# 3. Does NOT include LSK3DNet's SDS / CWS dynamic sparse pruning (`erk_sparse_core.py`),
#    keeping full dense kernel weights per the Seed-666 ENC_E3 protocol.

from functools import partial
from typing import Callable, Optional, Tuple, Union

import torch.nn as nn
import torch.nn.functional as F

from ....utils.spconv_utils import replace_feature, spconv


def _normalize_kernel_3d(kernel_size: Union[int, Tuple[int, int, int]]) -> Tuple[int, int, int]:
    if isinstance(kernel_size, int):
        k = (int(kernel_size), int(kernel_size), int(kernel_size))
    else:
        k = tuple(int(v) for v in kernel_size)
    if len(k) != 3 or any(v <= 0 or v % 2 == 0 for v in k):
        raise ValueError(f"Expected positive odd 3D kernel_size, got {kernel_size}")
    return k


class LSK3DSparseBasicBlock(spconv.SparseModule):
    """Ported `SparseBasicBlock` from `FengZicai/LSK3DNet/network/spvcnn.py`."""

    def __init__(
        self,
        large_kernel: Union[int, Tuple[int, int, int]],
        in_channels: int,
        out_channels: int,
        indice_key: str,
        norm_fn: Optional[Callable[[int], nn.Module]] = None,
    ):
        super().__init__()
        k3d = _normalize_kernel_3d(large_kernel)
        pad3d = tuple(v // 2 for v in k3d)
        k_tag = f"{k3d[0]}x{k3d[1]}x{k3d[2]}"

        if norm_fn is None:
            norm_fn = partial(nn.BatchNorm1d, eps=1e-3, momentum=0.01)

        self.large_kernel = k3d
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.indice_key = str(indice_key)
        self.shortcut_indice_key = f"{self.indice_key}_1x1"
        self.large_indice_key = f"{self.indice_key}_k{k_tag}"

        self.layers_in = spconv.SparseSequential(
            spconv.SubMConv3d(
                in_channels,
                out_channels,
                kernel_size=1,
                padding=0,
                indice_key=self.shortcut_indice_key,
                bias=False,
            ),
            norm_fn(out_channels),
        )
        self.layers = spconv.SparseSequential(
            spconv.SubMConv3d(
                in_channels,
                out_channels,
                kernel_size=k3d,
                padding=pad3d,
                indice_key=self.large_indice_key,
                bias=False,
            ),
            norm_fn(out_channels),
            nn.LeakyReLU(0.1),
            spconv.SubMConv3d(
                out_channels,
                out_channels,
                kernel_size=k3d,
                padding=pad3d,
                indice_key=self.large_indice_key,
                bias=False,
            ),
            norm_fn(out_channels),
        )

        self.weight_initialization()

    def weight_initialization(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)

    def forward(self, x):
        if x.features.shape[0] == 0:
            return x
        identity = self.layers_in(x)
        output = self.layers(x)
        return replace_feature(output, F.leaky_relu(output.features + identity.features, 0.1))
