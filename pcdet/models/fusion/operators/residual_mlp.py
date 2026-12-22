"""Zero-initialized residual MLP fusion operator: m * W2(GELU(W1([F_L; F_I; ctx])))."""
import torch
import torch.nn as nn

from .registry import register_operator


@register_operator('residual_mlp')
class ResidualMLPOperator(nn.Module):
    def __init__(self, c_l, c_i, c_ctx=0, hidden_dim=None, **kwargs):
        super().__init__()
        self.c_l = int(c_l)
        self.c_i = int(c_i)
        self.c_ctx = int(c_ctx)
        in_dim = self.c_l + self.c_i + self.c_ctx
        self.hidden_dim = int(hidden_dim) if hidden_dim is not None else max(self.c_l, 32)

        self.w1 = nn.Linear(in_dim, self.hidden_dim, bias=True)
        self.act = nn.GELU()
        self.w2 = nn.Linear(self.hidden_dim, self.c_l, bias=True)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.w1.weight, a=0.0, nonlinearity='relu')
        if self.w1.bias is not None:
            nn.init.zeros_(self.w1.bias)
        # Strict zero initialization on W2 weight and bias so initial residual delta == 0 identically.
        nn.init.zeros_(self.w2.weight)
        nn.init.zeros_(self.w2.bias)

    def forward(self, f_l, f_i, mask, ctx=None):
        """
        Args:
            f_l: (N, C_L) LiDAR feature tensor.
            f_i: (N, C_I) projected image feature tensor.
            mask: (N,) bool or 0/1 float validity mask (already includes modality dropout).
            ctx: optional dict; if ctx contains 'extra_features' (N, C_ctx), concatenate it.
        Returns:
            delta: (N, C_L) residual increment to be added to f_l.
        """
        if f_l.shape[0] == 0:
            return f_l.new_zeros(f_l.shape)

        inputs = [f_l, f_i]
        if self.c_ctx > 0:
            if ctx is None or 'extra_features' not in ctx:
                raise ValueError(f'ResidualMLPOperator expects ctx["extra_features"] of dim {self.c_ctx}')
            inputs.append(ctx['extra_features'].to(dtype=f_l.dtype))

        fused_in = torch.cat(inputs, dim=-1)
        delta = self.w2(self.act(self.w1(fused_in)))
        m = mask.to(device=delta.device, dtype=delta.dtype).unsqueeze(-1)
        return delta * m
