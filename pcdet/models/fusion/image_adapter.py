"""Shared 2D Image Adapter executed once per batch on cached DINOv2 feature maps."""
import torch.nn as nn


def _resolve_gn_groups(channels, preferred_groups=8):
    for g in range(min(preferred_groups, channels), 0, -1):
        if channels % g == 0:
            return g
    return 1


class ImageAdapter(nn.Module):
    """Conv1x1(in_dim -> out_dim) + GN/BN + GELU on (B, C, Hf, Wf) image features."""

    def __init__(self, in_channels=384, out_channels=64, norm_type='gn', gn_groups=8):
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.norm_type = str(norm_type).lower()

        conv = nn.Conv2d(self.in_channels, self.out_channels, kernel_size=1, bias=False)
        if self.norm_type == 'gn':
            groups = _resolve_gn_groups(self.out_channels, preferred_groups=int(gn_groups))
            norm = nn.GroupNorm(num_groups=groups, num_channels=self.out_channels)
        elif self.norm_type == 'bn':
            norm = nn.BatchNorm2d(self.out_channels, eps=1e-3, momentum=0.01)
        else:
            raise ValueError(f"Unsupported ADAPTER_NORM '{norm_type}', expected 'gn' or 'bn'")

        self.net = nn.Sequential(
            conv,
            norm,
            nn.GELU(),
        )
        self.init_weights()

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)

    def forward(self, image_feat):
        return self.net(image_feat)
