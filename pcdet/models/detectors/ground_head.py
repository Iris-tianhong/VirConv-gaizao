"""Auxiliary real-ground height regression from the virtual stride-four sparse tensor."""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


class GroundHead(nn.Module):
    def __init__(self, channels, voxel_size, bounds, pooling='mean', detach_features=False):
        super().__init__()
        if pooling not in ('mean', 'mean_z_stats'):
            raise ValueError('Unknown ground pooling: '+str(pooling))
        self.pooling = pooling
        self.detach_features = bool(detach_features)
        self.x0, self.y0, self.z0, _, _, self.z1 = map(float, bounds)
        self.dx, self.dy = (float(v)*4 for v in voxel_size[:2])
        # vir_conv2/3: k=3, s=2, p=1. Their receptive-field origin stays at
        # the original voxel center (0.5), rather than a coarse-bin center (2).
        self.z_step = float(voxel_size[2])*4
        self.z_origin = self.z0+float(voxel_size[2])*.5
        self.predict = nn.Sequential(nn.Conv2d(channels,32,3,padding=2,dilation=2),
                                     nn.ReLU(), nn.Conv2d(32,1,1))
        if pooling == 'mean_z_stats':
            # Preserve G1 initialization and RNG stream; learn new channels from zero.
            old = self.predict[0]
            with torch.random.fork_rng(devices=[]):
                expanded = nn.Conv2d(channels+2,32,3,padding=2,dilation=2)
            with torch.no_grad():
                expanded.weight.zero_()
                expanded.weight[:,:channels].copy_(old.weight)
                expanded.bias.copy_(old.bias)
            self.predict[0] = expanded

    def pool_bev(self, sparse, batch_size):
        # Collapse only Z, averaging actually active features at each batch/Y/X.
        h,w = map(int,sparse.spatial_shape[-2:])
        b,z,y,x = sparse.indices.long().unbind(1)
        flat = (b*h+y)*w+x
        feat = sparse.features
        sums = feat.new_zeros(batch_size*h*w,feat.shape[1]).index_add_(0,flat,feat)
        counts = torch.bincount(flat,minlength=batch_size*h*w)
        bev = (sums/counts.clamp_min(1).to(feat.dtype)[:,None]).view(batch_size,h,w,-1)
        if self.detach_features:
            # Only the auxiliary readout is detached; sparse.features still feeds detection.
            bev = bev.detach()
        if self.pooling == 'mean_z_stats':
            # FP32, two-pass population std: empty/singleton cells have std=0.
            # Coordinates are in the same augmented frame as features and targets.
            height = z.to(torch.float32)*self.z_step+self.z_origin
            denominator = counts.clamp_min(1).to(torch.float32)
            mean = height.new_zeros(batch_size*h*w).index_add_(0,flat,height)/denominator
            square = (height-mean[flat]).square()
            variance = height.new_zeros(batch_size*h*w).index_add_(0,flat,square)/denominator
            stats = torch.stack((mean,variance.clamp_min(0).sqrt()),dim=1)
            bev = torch.cat((bev,stats.view(batch_size,h,w,2).to(feat.dtype)),dim=-1)
        return bev, counts.view(batch_size,h,w)>0

    def forward(self, sparse, labels, batch_size, scale=None):
        h,w = map(int,sparse.spatial_shape[-2:])
        bev,active = self.pool_bev(sparse,batch_size)
        pred = self.predict(bev.permute(0,3,1,2).contiguous())[:,0]
        paths = F.conv2d(active[:,None].float(),pred.new_ones((1,1,3,3)).float(),
                         dilation=2,padding=2)[:,0]>0
        xy=(labels[:,1:3]-labels.new_tensor([self.x0,self.y0]))/labels.new_tensor([self.dx,self.dy])
        inside=(xy>=0).all(1)&(xy<xy.new_tensor([w,h])).all(1)&(labels[:,3]>=self.z0)&(labels[:,3]<self.z1)
        labels,xy=labels[inside],xy[inside]
        bi=labels[:,0].long()
        cell=xy.floor().long()
        same=active[bi,cell[:,1],cell[:,0]]
        uv=xy-.5
        base=uv.floor().long()
        frac=uv-base
        value=pred.new_zeros(len(bi))
        reachable=torch.zeros_like(bi,dtype=torch.bool)
        for i,j in ((0,0),(0,1),(1,0),(1,1)):
            ix,iy=base[:,0]+i,base[:,1]+j
            ok=(ix>=0)&(ix<w)&(iy>=0)&(iy<h)
            weight=(frac[:,0] if i else 1-frac[:,0])*(frac[:,1] if j else 1-frac[:,1])*ok
            ix,iy=ix.clamp(0,w-1),iy.clamp(0,h-1)
            value=value+pred[bi,iy,ix]*weight
            reachable |= (weight>0)&paths[bi,iy,ix]
        residual=value-labels[:,3]
        if scale is not None:
            residual=residual/scale[bi]
        if getattr(self, 'export_samples', False):
            if self.training:
                raise RuntimeError('Ground sample export requires evaluation mode')
            self.audit_samples = {
                'labels': labels.detach().cpu().numpy(),
                'prediction': value.detach().cpu().numpy(),
                'reachable': reachable.detach().cpu().numpy(),
                'same': same.detach().cpu().numpy(),
            }
        error=residual.abs().detach()
        losses,weights,metrics,errors=[],[],{},[]
        for lo,hi in ((0,30),(30,50),(50,70.4)):
            mask=(labels[:,4]>=lo)&(labels[:,4]<hi)
            valid=reachable&mask
            n=int(valid.sum())
            key='ground/'+str(lo)+'_'
            metrics.update({key+'total':int(mask.sum()),key+'same':int((same&mask).sum()),key+'reachable':n})
            values=error[valid]
            errors.append(values.cpu().numpy() if not self.training else None)
            if n:
                losses.append(F.smooth_l1_loss(residual[valid],torch.zeros_like(residual[valid])))
                weights.append(min(n/32.,1.))
                metrics[key+'mae']=values.mean().item()
                metrics[key+'p90']=np.percentile(values.cpu().numpy(),90).item()
        loss=sum(v*wgt for v,wgt in zip(losses,weights))/sum(weights) if losses else pred.sum()*0
        frames=[]
        for k in range(batch_size):
            far=(bi==k)&(labels[:,4]>=50)
            n=int(far.sum())
            nearest=None
            if n and active[k].any():
                spacing = xy.new_tensor([self.dx,self.dy])
                centers = (active[k].nonzero()[:,[1,0]].to(xy.dtype)+.5)*spacing
                queries = xy[far].detach()*spacing
                distances = [torch.cdist(chunk,centers,compute_mode='donot_use_mm_for_euclid_dist').min(1)[0]
                             for chunk in queries.split(32)]
                nearest = torch.cat(distances).mean().item()
            frames.append(dict(total=n,same=int(same[far].sum()),reachable=int(reachable[far].sum()),
                               mean_nearest_active_bev_m=nearest))
        return loss,metrics,errors,frames


def check_ground_gradients(detector,loss):
    groups={'head':list(detector.ground_head.parameters()),'real':[]}
    for name,param in detector.backbone_3d.named_parameters():
        group=name.split('.')[0]
        if group in ('vir_conv1','vir_conv2','vir_conv3'):
            groups.setdefault(group,[]).append(param)
        elif not group.startswith('vir_'):
            groups['real'].append(param)
    if set(groups)!={'head','real','vir_conv1','vir_conv2','vir_conv3'} or not groups['real']:
        raise RuntimeError('Unexpected VirConv-T backbone parameter groups')
    params=[p for group in groups.values() for p in group]
    grads=iter(torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True))
    result={}
    detached = detector.ground_head.detach_features
    for group,params in groups.items():
        connected=[g for g in (next(grads) for _ in params) if g is not None]
        norm=sum(g.detach().norm().item()**2 for g in connected)**.5
        expect_disconnected = group=='real' or (detached and group!='head')
        if (expect_disconnected and connected) or (not expect_disconnected and not (np.isfinite(norm) and norm>0)):
            raise RuntimeError('Unexpected ground gradient: '+group+' norm='+str(norm))
        result['ground/grad_'+group]=norm
        result['ground/grad_connected_'+group]=len(connected)
    result['ground/detach_features']=int(detached)
    return result
