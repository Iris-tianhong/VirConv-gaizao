from .roi_head_template import RoIHeadTemplate

from .ted_head import TEDMHead
from .ted_head_gated import TEDMHeadGated
from .voxelrcnn_head import VoxelRCNNHead
from .voxelrcnn_head_fusion import VoxelRCNNHeadFusion

__all__ = {
    'RoIHeadTemplate': RoIHeadTemplate,
    'TEDMHead': TEDMHead,
    'TEDMHeadGated': TEDMHeadGated,
    'VoxelRCNNHead': VoxelRCNNHead,
    'VoxelRCNNHeadFusion': VoxelRCNNHeadFusion,
}
