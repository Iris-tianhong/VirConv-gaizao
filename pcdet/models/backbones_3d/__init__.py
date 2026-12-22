from .pointnet2_backbone import PointNet2Backbone, PointNet2MSG
from .spconv_backbone import VirConv8x, VirConvL8x, VoxelBackBone8x
from .spconv_backbone_fusion import VoxelBackBone8xFusion
from .spconv_backbone_se import VirConv8xSE, VirConvL8xSE
from .enc_graft import VirConv8xEncBase, VirConv8xEncE3
__all__ = {
    'VirConv8x': VirConv8x,
    'VirConvL8x': VirConvL8x,
    'VoxelBackBone8x': VoxelBackBone8x,
    'VoxelBackBone8xFusion': VoxelBackBone8xFusion,
    'PointNet2Backbone': PointNet2Backbone,
    'PointNet2MSG': PointNet2MSG,
    'VirConv8xSE': VirConv8xSE,
    'VirConvL8xSE': VirConvL8xSE,
    'VirConv8xEncBase': VirConv8xEncBase,
    'VirConv8xEncE3': VirConv8xEncE3,
}
