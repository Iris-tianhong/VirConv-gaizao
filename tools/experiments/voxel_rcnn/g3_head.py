"""Paired far-face refinement of frozen Voxel R-CNN Car detections. Units: metres."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

GROUPS = ('G3-1', 'G3-2')
N, CAP = 216, 64
LIMIT = .8


def make_template(root, entries, train_ids):
    """Multi-instance surface prior from audited mini Car returns, no val shapes."""
    allowed = set(train_ids)
    clouds = []
    for item in sorted(entries, key=lambda k: (k['image_idx'], k['gt_idx'])):
        if item['image_idx'] not in allowed or item['name'] != 'Car':
            raise ValueError('Non-training Car in template')
        if item['difficulty'] < 0 or item['num_points_in_gt'] < 128:
            continue
        box = item['box3d_lidar']
        c, s = np.cos(box[6]), np.sin(box[6])
        xyz = np.fromfile(str(root / item['path']), dtype=np.float32).reshape(-1, 4)[:, :3]
        q = xyz @ np.array([[c,-s,0],[s,c,0],[0,0,1]]) / box[3:6]
        q = q[(np.abs(q) <= .5).all(1) & (q[:, 2] > -.46)]
        if len(q):
            clouds.append(q[::max(1, len(q)//256)][:256])
    if not clouds:
        raise ValueError('No usable training surfaces')
    # Heading may flip pi. Fold to a quadrant, then mirror both horizontal axes.
    cloud = np.concatenate(clouds)
    cloud[:, :2] = np.abs(cloud[:, :2])
    hist, edges = np.histogramdd(cloud, bins=(32,16,32), range=((0,.5),(0,.5),(-.5,.5)))
    cells = np.argwhere(hist >= max(3, hist.max()*.01))
    if len(cells) < N//4:
        raise ValueError('Insufficient template support')
    points = np.stack([((e[1:]+e[:-1])/2)[cells[:, i]] for i,e in enumerate(edges)], 1)
    dist = np.full(len(points), np.inf)
    j = int(hist[tuple(cells.T)].argmax())
    ids = []
    for _ in range(N//4):
        ids.append(j)
        dist = np.minimum(dist, (((points-points[j])*[4.,1.7,1.55])**2).sum(1))
        j = int(dist.argmax())
    prior = np.concatenate([points[ids]*[a,b,1] for a in (-1,1) for b in (-1,1)])
    return torch.from_numpy(prior.astype(np.float32)), len(clouds)


def far_axis(box):
    axis = torch.stack((box[:, 6].cos(), box[:, 6].sin()), 1)
    return torch.where((box[:, :2]*axis).sum(1, keepdim=True) < 0, -axis, axis)


def shift(box, delta):
    # The near face stays fixed, even when heading is reversed.
    out = box.clone()
    out[:, :2] += far_axis(box) * (.5*delta[:, None])
    out[:, 3] += delta
    return out


def far_target(box, gt):
    return ((gt[:, :2]-box[:, :2])*far_axis(box)).sum(1) + .5*(gt[:, 3]-box[:, 3])


def local_points(xyz, boxes):
    r = xyz[None, :, :3]-boxes[:, None, :3]
    u = far_axis(boxes)[:, None]
    return torch.stack(((r[:, :, :2]*u).sum(2),
                        r[:, :, 1]*u[:, :, 0]-r[:, :, 0]*u[:, :, 1], r[:, :, 2]), 2)


@torch.no_grad()
def observations(points, boxes, batch_index, batch_size):
    obs = boxes.new_zeros((len(boxes), CAP, 3))
    mask = torch.zeros((len(boxes), CAP), device=boxes.device, dtype=torch.bool)
    pos = torch.arange(CAP, device=boxes.device)[None]
    for b in range(batch_size):
        ids = (batch_index == b).nonzero().flatten()
        scene = points[points[:, 0] == b, 1:4]
        if not len(ids) or not len(scene):
            continue
        bb = boxes[ids]
        p = local_points(scene, bb)
        q = p / bb[:, None, 3:6]
        # Allow observations beyond an underestimated far face, avoid extending below it.
        inside = ((q[:,:,0] >= -.55) & (p[:,:,0] <= bb[:,3:4]/2+LIMIT) &
                  (q[:,:,1].abs() <= .56) & (q[:,:,2] >= -.45) & (q[:,:,2] <= .55))
        n = inside.long().sum(1, keepdim=True)
        ranks = (pos*n)//n.clamp(min=1, max=CAP)+1
        ix = torch.searchsorted(inside.long().cumsum(1), ranks).clamp(max=len(scene)-1)
        valid = pos < n
        obs[ids] = p.gather(1, ix[:,:,None].expand(-1,-1,3)).masked_fill(~valid[:,:,None], 0.)
        mask[ids] = valid
    return obs, mask


class Refiner(nn.Module):
    def __init__(self, prior, generate):
        super().__init__()
        self.generate = generate
        self.register_buffer('prior', prior.clone())
        self.register_buffer('bins', torch.arange(-8,9).float()*.1)
        # Equal parameter budgets. G3-1 uses a generic latent vector of the same width.
        self.point = nn.Sequential(nn.Linear(3,32), nn.ReLU(), nn.Linear(32,48), nn.ReLU())
        self.encode = nn.Sequential(nn.Linear(256+48+8,128), nn.ReLU(), nn.Linear(128,96), nn.ReLU())
        self.decode = nn.Sequential(nn.Linear(96,48), nn.ReLU(), nn.Linear(48,N*3))
        self.readout = nn.Sequential(nn.Linear(N*3,64), nn.ReLU())
        self.output = nn.Sequential(nn.Linear(64,64), nn.ReLU(), nn.Linear(64,18))
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)
        d2 = (((prior[:,None]-prior[None])*prior.new_tensor([4.,1.7,1.55]))**2).sum(2)
        self.register_buffer('smooth', torch.softmax(-d2/(2*.32**2), 1))

    def forward(self, box, score, features, obs, mask):
        size = box[:,3:6]
        u = far_axis(box)
        r = box[:,:2].norm(dim=1, keepdim=True).clamp(min=.01)
        view = box[:,:2]/r
        aux = torch.cat((size, (view*u).sum(1,keepdim=True),
                         (view[:,1]*u[:,0]-view[:,0]*u[:,1])[:,None], r/70.,
                         score[:,None], mask.float().mean(1,keepdim=True)), 1)
        pts = self.point(obs/size[:,None])
        pooled = pts.masked_fill(~mask[:,:,None], 0.).max(1)[0]
        h = self.encode(torch.cat((features, pooled, aux), 1))
        code = self.decode(h).tanh()
        xyz = None
        if self.generate:
            # A shared low-dimensional code deforms neighbouring surface sites coherently.
            field = torch.matmul(self.smooth, code.view(-1,N,3))
            scale = size.new_tensor([LIMIT,.20,.20])
            fraction = self.prior[:,0:1]+.5
            deform = torch.cat((field[:,:,:1]*fraction, field[:,:,1:]), 2)*scale
            base = self.prior[None]*size[:,None]
            xyz = base+deform
            # Match generated sites to real returns. Unseen sites retain their deformation.
            d = torch.cdist(xyz, obs).masked_fill(~mask[:,None,:], 1e4)
            distance, idx = d.min(2)
            nearest = obs.gather(1, idx[:,:,None].expand(-1,-1,3))
            support = torch.exp(-.5*(distance/.30)**2)[:,:,None]
            code = ((xyz-base + support*(xyz-nearest))/scale).reshape(-1,N*3)
        # No shortcut from the feature encoder to the boundary or quality logits.
        logits = self.output(self.readout(code))
        prob = logits[:,:-1].softmax(1)
        # Pair symmetric bins to make the initial correction bitwise zero.
        raw = ((prob[:,9:]-prob[:,:8].flip(1))*self.bins[9:]).sum(1)
        gate = logits[:,-1].sigmoid()
        delta = (raw*gate).masked_fill(~mask.any(1), 0.)
        return dict(delta=delta, raw=raw, gate=gate, logits=logits, xyz=xyz)


def objective(out, box, obs, mask, gt, iou):
    """GT is used only after prediction. Ignore ambiguous matches for the gate."""
    target = far_target(box, gt)
    pos = (iou >= .55) & mask.any(1)
    neg = iou < .25
    logits = out['logits']
    # Two-bin supervision, continuous within each 10 cm interval.
    index = (target.clamp(-LIMIT,LIMIT)*10+8).clamp(0,16)
    left = index.long().clamp(max=15)
    w = index-left.float()
    ce = F.cross_entropy(logits[:,:-1], left, reduction='none')*(1-w)
    ce = ce + F.cross_entropy(logits[:,:-1], left+1, reduction='none')*w
    gain = target.abs()-(target-out['raw'].detach()).abs()
    quality = (.5+gain/.10).clamp(0,1).masked_fill(~pos, 0.)
    bce = F.binary_cross_entropy_with_logits(logits[:,-1], quality, reduction='none')
    def mean(x, m):
        return (x*m.float()).sum()/m.float().sum().clamp(min=1)
    reg = F.smooth_l1_loss(10*out['delta'], 10*target, reduction='none')
    loss = mean(ce+.5*reg+.25*bce, pos)+.1*mean(bce, neg)
    surface = loss.new_zeros(())
    if out['xyz'] is not None and pos.any().item():
        # One-sided fit to observed in-GT points. Unknown surfaces are not empty space.
        xyz = out['xyz'][pos]
        p, b, g = obs[pos], box[pos], gt[pos]
        u = far_axis(b)
        dx = p[:,:,0]*u[:,0:1]-p[:,:,1]*u[:,1:2]+(b[:,0]-g[:,0])[:,None]
        dy = p[:,:,1]*u[:,0:1]+p[:,:,0]*u[:,1:2]+(b[:,1]-g[:,1])[:,None]
        dz = p[:,:,2]+(b[:,2]-g[:,2])[:,None]
        c, s = g[:,6:7].cos(), g[:,6:7].sin()
        local = torch.stack((dx*c+dy*s, dy*c-dx*s, dz), 2)
        valid = mask[pos] & (local.abs() <= .5*g[:,None,3:6]).all(2)
        fit = mean(torch.cdist(p,xyz).min(2)[0].clamp(max=.4), valid)
        # Supervise longitudinal displacement at the template's far end.
        edge = xyz[:,:,0].max(1)[0]-.5*b[:,3]
        surface = fit + F.smooth_l1_loss(edge*5, target[pos]*5)
        loss = loss+.2*surface
    stats = dict(loss=loss.item(), positive=int(pos.sum().item()), shape_loss=surface.item(),
                 gate=mean(out['gate'],pos).item(), change_m=mean(out['delta'].abs(),pos).item(),
                 before_m=mean(target.abs(),pos).item(),
                 after_m=mean((target-out['delta']).abs(),pos).item())
    return loss, stats

