"""Two-scale BEV adapters for the three supplied image backbones."""
import torch
from torch import nn
from torch.nn import functional as F

from . import lol, lsnet, overlock


def conv(cin, cout, stride=1, kernel=3):
    return nn.Sequential(nn.Conv2d(cin, cout, kernel, stride, kernel//2, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU())


class BEV(nn.Module):
    num_bev_features_post = 256

    def __init__(self):
        super().__init__()
        self.stem = conv(256, 64, kernel=1)
        self.high = conv(64, 128, kernel=1)
        self.low = conv(128, 128, kernel=1)

    def forward(self, batch):
        x = batch['spatial_features']
        fine, coarse = self.encode(self.stem(x))
        up = F.interpolate(self.low(coarse), size=x.shape[-2:], mode='bilinear', align_corners=False)
        batch['st_features_2d'] = torch.cat((self.high(fine), up), 1)
        return batch


class LOLBEVBackbone(BEV):
    def __init__(self):
        super().__init__()
        self.base = lol.Block(0, 64, 64, 3, 2, True, False, 0.)
        self.down = lol.Downsample(64, 128)
        self.overview = nn.Sequential(lol.Downsample(128, 64),
                                      lol.Block(3, 64, 64, 7, 3, True, False, .04))
        self.focus = lol.Block(4, 128, 64, 7, 3, False, False, .07)
        self.down_focus = lol.Downsample(128, 128)
        self.refine = lol.Block(5, 128, 64, 7, 3, False, True, .10)
        self.merge = conv(192, 128, kernel=1)
        for layer in self.modules():
            if isinstance(layer, lol.LayerScale):
                nn.init.constant_(layer.weight, 1e-5)
                nn.init.zeros_(layer.bias)

    def encode(self, x):
        fine = self.base(x)
        mid = self.down(fine)
        # Bound joint attention to 25x22 + 13x11 tokens for KITTI.
        z = F.avg_pool2d(mid, 4, 4, ceil_mode=True)
        z, ctx = self.focus(z, self.overview(z))
        z, ctx = self.refine(self.down_focus(z), ctx)
        delta = self.merge(torch.cat((z, ctx), 1))
        return fine, mid + F.interpolate(delta, size=mid.shape[-2:], mode='bilinear', align_corners=False)


class OverLoCKBEVBackbone(BEV):
    def __init__(self):
        super().__init__()
        self.base = overlock.RepConvBlock(64, mlp_ratio=2)
        self.down = conv(64, 128, 2)
        self.overview = nn.Sequential(conv(128, 128, 2), overlock.RepConvBlock(128, mlp_ratio=3))
        self.project = nn.Conv2d(128, 32, 1)
        self.focus = overlock.DynamicConvBlock(128, 128, is_first=True, drop_path=.05)
        self.down_focus = overlock.CTXDownsample(128, 128)
        self.refine = overlock.DynamicConvBlock(128, 128, is_last=True, drop_path=.1)
        self.merge = conv(160, 128, kernel=1)

    def encode(self, x):
        fine = self.base(x)
        mid = self.down(fine)
        z = F.avg_pool2d(mid, 2, 2, ceil_mode=True)
        ctx = self.project(self.overview(z))
        up = F.interpolate(ctx, size=z.shape[-2:], mode='bilinear', align_corners=False)
        z, state = self.focus(z, up, up)
        z, state = self.down_focus(z, state)
        z, _ = self.refine(z, state, ctx)
        return fine, mid + F.interpolate(self.merge(z), size=mid.shape[-2:], mode='bilinear', align_corners=False)


class LSNetBEVBackbone(BEV):
    def __init__(self):
        super().__init__()
        stages = []
        for i, (cin, cout, depth, heads) in enumerate(((64, 128, 2, 3), (128, 256, 8, 3),
                                                       (256, 384, 10, 4)), 1):
            stages.append(nn.Sequential(
                lsnet.Conv2d_BN(cin, cin, 3, 2, 1, groups=cin), lsnet.Conv2d_BN(cin, cout),
                *(lsnet.Block(cout, 16, heads, cout/(16*heads), (25, 22), i, j)
                  for j in range(depth))))
        self.stage2, self.stage3, self.stage4 = stages
        self.merge = conv(384, 128, kernel=1)

    def encode(self, x):
        mid = self.stage2(x)
        deep = self.merge(self.stage4(self.stage3(mid)))
        return x, mid + F.interpolate(deep, size=mid.shape[-2:], mode='bilinear', align_corners=False)


BACKBONES = {'lol': LOLBEVBackbone, 'overlock': OverLoCKBEVBackbone, 'lsnet': LSNetBEVBackbone}
