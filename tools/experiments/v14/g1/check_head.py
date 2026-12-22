"""Independent CPU check for dilation holes, interpolation, batch isolation and gradients."""
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'pcdet/models/detectors'))
from ground_head import GroundHead, check_ground_gradients


def main():
    head = GroundHead(2,[.25,.25,.25],[0,0,-3,10,10,1])
    for p in head.parameters():
        nn.init.constant_(p,.1)
    backbone=nn.Module()
    for name in ['vir_conv1','vir_conv2','vir_conv3','conv1']:
        layer=nn.Linear(2,2)
        nn.init.eye_(layer.weight)
        nn.init.zeros_(layer.bias)
        setattr(backbone,name,layer)
    features=backbone.vir_conv3(backbone.vir_conv2(backbone.vir_conv1(torch.ones(1,2))))
    sparse=SimpleNamespace(indices=torch.tensor([[0,0,4,4]]),features=features,spatial_shape=(10,10,10))
    labels=torch.tensor([[0,4.5,4.5,-1,55],[0,5.5,4.5,-1,55],[0,6.5,4.5,-1,55],
                         [0,5.75,4.5,-1,55],[1,4.5,4.5,-1,55]])
    loss,stats,_,frames=head(sparse,labels,2)
    assert (stats['ground/50_total'],stats['ground/50_same'],stats['ground/50_reachable'])==(5,1,3)
    assert frames[1]['reachable']==0 and frames[1]['mean_nearest_active_bev_m'] is None
    norms=check_ground_gradients(SimpleNamespace(backbone_3d=backbone,ground_head=head),loss)
    loss.backward()
    assert backbone.conv1.weight.grad is None
    empty=head(sparse,labels[:0],2)[0]
    assert empty.item()==0 and empty.requires_grad
    print('Support, empty batch and gradient isolation passed.',norms)


if __name__=='__main__':
    main()
