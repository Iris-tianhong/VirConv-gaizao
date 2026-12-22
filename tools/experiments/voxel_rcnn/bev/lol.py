# Adapted from leomqyu/Light-OverLoCK models/lol.py for rectangular BEV and legacy torch.
import torch
from torch import nn
from torch.nn import functional as F


def attention(q, k, v):
    if hasattr(F, 'scaled_dot_product_attention'):
        return F.scaled_dot_product_attention(q, k, v)
    return ((q @ k.transpose(-2, -1)) * (q.size(-1) ** -.5)).softmax(-1) @ v


class RoPE(nn.Module):
    def __init__(self, heads, size):
        super().__init__()
        mag = 1 / (10 ** (torch.arange(0, 16, 4).float() / 16))
        angle = torch.rand(heads, 1, generator=torch.Generator().manual_seed(42)) * 2 * 3.141592653589793
        angle = torch.cat((angle, angle + 3.141592653589793 / 2), dim=-1)
        self.freqs = nn.Parameter(torch.stack([fn(angle).repeat_interleave(4, 1) * mag.repeat(2)
                                               for fn in (torch.cos, torch.sin)]))
        t = torch.arange(size * size, dtype=torch.float32)
        self.register_buffer("freqs_t_x", t % size, persistent=False)
        self.register_buffer("freqs_t_y", (t / size).floor(), persistent=False)

    def forward(self, h, w, target=None):
        if target is None and h == w and h * w == self.freqs_t_x.numel():
            x, y = self.freqs_t_x, self.freqs_t_y
        else:
            th, tw = target or (h, w)
            x = (torch.arange(w, device=self.freqs.device) + 0.5) * (tw / w) - 0.5
            y = (torch.arange(h, device=self.freqs.device) + 0.5) * (th / h) - 0.5
            x, y = x.repeat(h), y.repeat_interleave(w)
        f = self.freqs.float()
        phase = x.float()[:, None] * f[0, :, None] + y.float()[:, None] * f[1, :, None]
        return torch.polar(torch.ones_like(phase), phase)


def rotate(x, phase):
    pairs = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2).contiguous())
    return torch.view_as_real(pairs * phase).flatten(-2).to(x.dtype)


class MKA(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.q = nn.Conv2d(dim, dim, 1)
        self.v = nn.Conv2d(dim, dim, 1)
        for name in ("mem_q", "mem_k", "mem_v"):
            m = torch.empty(1, dim // 16, 7, 7, 16)
            setattr(self, name, nn.Parameter(nn.init.trunc_normal_(m, std=0.02)))
        self.attn_gate_proj = nn.Conv2d(dim, dim, 1)
        self.proj = nn.Conv2d(dim, dim, 1)
        self.rope = RoPE(dim // 16, 7)

    def forward(self, x):
        b, c, h, w = x.shape

        def tokens(t):
            return t.flatten(2).reshape(b, c // 16, 16, h * w).transpose(2, 3)

        def memory(m):
            if (h, w) != (7, 7):
                m = m.permute(0, 1, 4, 2, 3).reshape(1, c, 7, 7)
                m = F.interpolate(m, (h, w), mode="bilinear", align_corners=False)
                return tokens(m.expand(b, -1, -1, -1)).to(x.dtype)
            return m.flatten(2, 3).to(x.dtype).expand(b, -1, -1, -1)

        phase = self.rope(h, w)
        q = rotate(tokens(self.q(x)) + memory(self.mem_q), phase)
        k = rotate(memory(self.mem_k), phase)
        v = tokens(self.v(x)) + memory(self.mem_v)
        y = attention(q, k, v).transpose(2, 3).reshape_as(x)
        return self.proj(y * self.attn_gate_proj(x).sigmoid())


class OFJA(nn.Module):
    def __init__(self, dim, size):
        super().__init__()
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.attn_gate_proj = nn.Linear(dim, dim)
        self.proj = nn.Linear(dim, dim)
        self.rope = RoPE(dim // 16, size)

    def forward(self, x, ctx):
        h, w = x.shape[-2:]
        oh, ow = ctx.shape[-2:]
        seq = torch.cat((ctx.flatten(2).transpose(1, 2), x.flatten(2).transpose(1, 2)), dim=1)
        phase = torch.cat((self.rope(oh, ow, (h, w)), self.rope(h, w)), dim=1)

        def heads(proj):
            return proj(seq).reshape(seq.size(0), seq.size(1), -1, 16).transpose(1, 2)

        q, k = rotate(heads(self.q), phase), rotate(heads(self.k), phase)
        v = heads(self.v)
        y = attention(q, k, v).transpose(1, 2).flatten(2)
        y = self.proj(y * self.attn_gate_proj(seq).sigmoid()).transpose(1, 2)
        context, focus = y.split((oh * ow, h * w), dim=2)
        return focus.reshape_as(x), context.reshape_as(ctx)


BRANCHES = {
    3: [((3, 3), 1), ((1, 3), 1), ((3, 1), 1)],
    7: [(7, 1), (5, 1), (3, 1), (3, 2), (3, 3), ((5, 7), 1), ((7, 5), 1)],
    9: [(5, 1), (7, 1), (5, 2), (3, 3), (3, 4)],
    11: [(5, 1), (7, 1), (5, 2), (3, 3), (3, 4), (3, 5)],
    13: [(5, 1), (7, 1), (7, 2), (3, 3), (3, 4), (3, 5)],
}


class RepDWConv(nn.Module):
    def __init__(self, c, kernel):
        super().__init__()
        self.lk_origin = nn.Conv2d(c, c, kernel, padding=kernel // 2, groups=c, bias=False)
        self.origin_bn = nn.BatchNorm2d(c)
        self.branches = []
        for k, d in BRANCHES[kernel]:
            name = f"k{k}_{d}"
            self.branches.append(name)
            shape = (k, k) if isinstance(k, int) else k
            pad = tuple(d * (n // 2) for n in shape)
            conv = nn.Conv2d(c, c, k, padding=pad, groups=c, dilation=d, bias=False)
            setattr(self, "dil_conv_" + name, conv)
            setattr(self, "dil_bn_" + name, nn.BatchNorm2d(c))

    def forward(self, x):
        y = self.origin_bn(self.lk_origin(x.contiguous()))
        for name in self.branches:
            y = y + getattr(self, "dil_bn_" + name)(getattr(self, "dil_conv_" + name)(x))
        return y


class RepFullConv(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 3, 2, 1)
        self.repconv = nn.Conv2d(cin, cout, 1, 2)
        self.repconv_1xn = nn.Conv2d(cin, cout, (1, 3), 2, (0, 1))
        self.repconv_nx1 = nn.Conv2d(cin, cout, (3, 1), 2, (1, 0))
        self.bn = nn.BatchNorm2d(cout)

    def forward(self, x):
        return self.bn(self.conv(x) + self.repconv(x) + self.repconv_1xn(x) + self.repconv_nx1(x))


class Downsample(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.proj = RepFullConv(cin, cout)
        self.norm = nn.GroupNorm(1, cout)

    def forward(self, x):
        return self.norm(self.proj(x))


class ConvBN(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__()
        self.add_module("c", nn.Conv2d(cin, cout, 1, bias=False))
        self.add_module("bn", nn.BatchNorm2d(cout))


class SE(nn.Module):
    def __init__(self, dim):
        super().__init__()
        hidden = ((dim // 4 + 4) // 8) * 8
        self.fc1 = nn.Conv2d(dim, hidden, 1)
        self.fc2 = nn.Conv2d(hidden, dim, 1)

    def forward(self, x):
        y = self.fc1(x.mean((2, 3), keepdim=True)).relu()
        return x * self.fc2(y).sigmoid()


class ChannelMixer(nn.Module):
    def __init__(self, c, ratio, swiglu):
        super().__init__()
        hidden = int(c * ratio)
        self.swiglu = swiglu
        if swiglu:
            self.fc1 = nn.Linear(c, hidden * 2)
            self.fc2 = nn.Linear(hidden, c)
        else:
            self.fc_norm1 = ConvBN(c, hidden)
            self.fc_norm2 = ConvBN(hidden, c)

    def forward(self, x):
        if self.swiglu:
            a, b = self.fc1(x.flatten(2).transpose(1, 2)).chunk(2, dim=-1)
            return self.fc2(F.silu(a) * b).transpose(1, 2).reshape_as(x)
        return self.fc_norm2(F.gelu(self.fc_norm1(x)))


class TokenMixer(nn.Module):
    def __init__(self, stage, dim, ctx_dim, kernel):
        super().__init__()
        self.width = 0
        self.branches = nn.ModuleList()
        if stage == 3:
            self.width = dim // 2
            self.branches.append(MKA(self.width))
        if stage >= 4:
            self.width = ctx_dim
            self.branches.append(OFJA(ctx_dim, 14 if stage == 4 else 7))
        self.branches.append(RepDWConv(dim - self.width, kernel))

    def forward(self, x, ctx):
        if not self.width:
            return self.branches[0](x), None
        a, b = x[:, :self.width], x[:, self.width:]
        if ctx is None:
            a = self.branches[0](a)
        else:
            a, ctx = self.branches[0](a, ctx)
        return torch.cat((a, self.branches[1](b)), dim=1), ctx


class LayerScale(nn.Conv2d):
    def __init__(self, dim):
        super().__init__(dim, dim, 1, groups=dim)


class Block(nn.Module):
    def __init__(self, stage, dim, ctx_dim, kernel, ratio, se, swiglu, drop):
        super().__init__()
        self.norm1 = nn.GroupNorm(1, dim)
        if stage >= 4:
            self.ctx_norm1 = nn.GroupNorm(1, ctx_dim)
            self.ctx_layer_scale_1 = LayerScale(ctx_dim)
        self.token_mixer = TokenMixer(stage, dim, ctx_dim, kernel)
        self.token_mixer_se = SE(dim) if se else nn.Identity()
        self.norm2 = nn.GroupNorm(1, dim)
        self.channel_mixer = ChannelMixer(dim, ratio, swiglu)
        self.feat_layer_scale_1 = LayerScale(dim)
        self.feat_layer_scale_2 = LayerScale(dim)
        self.drop = drop

    def mask(self, x):
        if not self.training or not self.drop:
            return 1.0
        keep = 1.0 - self.drop
        return x.new_empty((len(x), 1, 1, 1)).bernoulli_(keep).div_(keep)

    def forward(self, x, ctx=None):
        z = self.ctx_norm1(ctx) if ctx is not None else None
        dx, dc = self.token_mixer(self.norm1(x), z)
        mask = self.mask(x)
        x = self.token_mixer_se(x + mask * self.feat_layer_scale_1(dx))
        if ctx is not None:
            ctx = ctx + mask * self.ctx_layer_scale_1(dc)
        x = x + self.mask(x) * self.feat_layer_scale_2(self.channel_mixer(self.norm2(x)))
        return x if ctx is None else (x, ctx)
