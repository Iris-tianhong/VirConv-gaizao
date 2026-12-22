"""Per-level residual fusion block for sparse voxels (L1/L2) and RoI grid points (L3)."""
import torch
import torch.nn as nn

from .operators import build_fusion_operator


EXTRA_INPUT_DIMS = {
    'local_grid_xyz': 3,
    'depth': 1,
}


def sample_frame_keep_mask(batch_size, drop_prob, training, device):
    """Frame-wise modality dropout mask: True = keep image modality, False = zero out frame mask m."""
    if (not training) or drop_prob <= 0.0:
        return torch.ones((batch_size,), dtype=torch.bool, device=device)
    if drop_prob >= 1.0:
        return torch.zeros((batch_size,), dtype=torch.bool, device=device)
    return torch.rand((batch_size,), device=device) >= float(drop_prob)


class PointFeatureFusionBlock(nn.Module):
    """
    Executes at a fusion site (L1, L2, or L3):
      1. Projects 3D query points & samples shared 64-d adapted image features via Projector.
      2. Maps 64 -> C_I with level-specific Linear(64 -> C_I) (default C_I = C_L, dynamically determined).
      3. Applies frame-level modality dropout directly to validity mask m.
      4. Computes F_out = F_L + op(F_L, F_I, m, ctx).
    """

    def __init__(self, c_l, adapter_dim=64, c_i=None, operator_name='residual_mlp',
                 extra_inputs=None, modality_dropout=0.0):
        super().__init__()
        self.c_l = int(c_l)
        self.adapter_dim = int(adapter_dim)
        self.c_i = int(c_i) if (c_i is not None and str(c_i).lower() != 'match') else self.c_l
        self.extra_inputs = list(extra_inputs) if extra_inputs else []
        self.modality_dropout = float(modality_dropout)

        c_ctx = 0
        for name in self.extra_inputs:
            if name not in EXTRA_INPUT_DIMS:
                raise KeyError(f"Unsupported EXTRA_INPUT '{name}'. Supported: {sorted(EXTRA_INPUT_DIMS)}")
            c_ctx += EXTRA_INPUT_DIMS[name]
        self.c_ctx = c_ctx

        self.img_linear = nn.Linear(self.adapter_dim, self.c_i, bias=True)
        nn.init.xavier_uniform_(self.img_linear.weight)
        nn.init.zeros_(self.img_linear.bias)

        self.operator = build_fusion_operator(
            operator_name,
            c_l=self.c_l,
            c_i=self.c_i,
            c_ctx=self.c_ctx,
        )

    def _build_ctx(self, aux, extra_ctx, dtype, device):
        ctx = {'aux': aux}
        if extra_ctx:
            ctx.update(extra_ctx)
        if not self.extra_inputs:
            return ctx

        parts = []
        for name in self.extra_inputs:
            if name == 'depth':
                parts.append(aux['depth'].unsqueeze(-1).to(device=device, dtype=dtype))
            elif name == 'local_grid_xyz':
                if extra_ctx is None or 'local_grid_xyz' not in extra_ctx:
                    raise KeyError("EXTRA_INPUTS requested 'local_grid_xyz' but it was not provided in extra_ctx")
                parts.append(extra_ctx['local_grid_xyz'].to(device=device, dtype=dtype))
        ctx['extra_features'] = torch.cat(parts, dim=-1)
        return ctx

    def forward(self, f_l, xyz, batch_idx, batch_dict, projector, extra_ctx=None):
        if 'adapted_image_feat' not in batch_dict:
            raise KeyError("Missing 'adapted_image_feat' in batch_dict; run shared ImageAdapter before fusion blocks")
        adapted_feat = batch_dict['adapted_image_feat']
        batch_size = adapted_feat.shape[0]

        sampled_feat, raw_valid, aux = projector(
            xyz=xyz,
            batch_idx=batch_idx,
            batch_dict=batch_dict,
            image_feat=adapted_feat,
        )

        frame_keep = batch_dict.get('fusion_frame_keep', None)
        if frame_keep is None:
            frame_keep = sample_frame_keep_mask(
                batch_size=batch_size,
                drop_prob=self.modality_dropout,
                training=self.training,
                device=f_l.device,
            )
        effective_valid = raw_valid & frame_keep[batch_idx.long()]

        f_i = self.img_linear(sampled_feat.to(dtype=f_l.dtype))
        ctx = self._build_ctx(aux=aux, extra_ctx=extra_ctx, dtype=f_l.dtype, device=f_l.device)
        delta = self.operator(f_l, f_i, effective_valid, ctx=ctx)
        f_out = f_l + delta
        return f_out, raw_valid, effective_valid, aux
