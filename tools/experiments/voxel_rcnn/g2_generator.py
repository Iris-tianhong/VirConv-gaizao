"""Same conditional point model, two training objectives in normalized RoI coordinates."""
import hashlib

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .g2_pairs import GRID, MAX_OBS, N
from .mini_train import SEED, seed_all

GROUPS = ('G2-1', 'G2-2')
UPDATES = 1200
PAIR_BATCH = 32
FLOW_STEPS = 4
SIGMA = .15


class Completion(nn.Module):
    def __init__(self, group):
        super().__init__()
        if group not in GROUPS:
            raise ValueError(group)
        self.flow = group == 'G2-2'
        self.register_buffer('anchors', torch.from_numpy(GRID.copy()))
        self.encode = nn.Sequential(nn.Linear(3, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU())
        # The current state and time are zero for direct displacement regression.
        self.token = nn.Sequential(nn.Linear(64+3+3+3+1, 96), nn.SiLU(), nn.Linear(96, 64), nn.SiLU())
        self.out = nn.Sequential(nn.Linear(128, 96), nn.SiLU(), nn.Linear(96, 3))

    def condition(self, obs, count):
        valid = torch.arange(MAX_OBS, device=obs.device)[None] < count[:, None]
        obs = obs.masked_fill(~valid[..., None], 0.)
        global_feat = self.encode(obs).masked_fill(~valid[..., None], 0.).amax(1)
        a = self.anchors.expand(len(obs), -1, -1)
        distance = torch.cdist(a, obs).masked_fill(~valid[:, None], float('inf'))
        nearest = obs.gather(1, distance.argmin(-1)[..., None].expand(-1, -1, 3))
        return torch.cat((global_feat[:, None].expand(-1, N, -1), a, nearest), -1)

    def field(self, cond, state, t):
        h = self.token(torch.cat((cond, state, t.expand(-1, N, 1)), -1))
        context = h.amax(1, keepdim=True).expand_as(h)
        return self.out(torch.cat((h, context), -1))

    def objective(self, obs, count, target, rng):
        cond = self.condition(obs, count)
        end = target - self.anchors
        if not self.flow:
            return F.mse_loss(self.field(cond, torch.zeros_like(end), obs.new_zeros(len(obs),1,1)), end)
        # Straight path between noisy anchor offsets and the assigned observations.
        start = SIGMA * torch.randn(end.shape, generator=rng, device=end.device)
        t = torch.rand((len(obs), 1, 1), generator=rng, device=obs.device)
        xt = (1-t)*start + t*end
        return F.mse_loss(self.field(cond, xt, t), end-start)

    def forward(self, obs, count, rng=None):
        cond = self.condition(obs, count)
        x = obs.new_zeros(len(obs), N, 3)
        t = obs.new_zeros(len(obs), 1, 1)
        if not self.flow:
            return self.anchors + self.field(cond, x, t)
        x.normal_(std=SIGMA, generator=rng)
        for i in range(FLOW_STEPS):
            x = x + self.field(cond, x, t + i/FLOW_STEPS)/FLOW_STEPS
        return self.anchors + x


@torch.no_grad()
def measure(model, bank, device):
    model.eval()
    values = []
    rng = torch.Generator(device=device).manual_seed(SEED+90)
    for idx in torch.as_tensor(np.flatnonzero(bank['test'])).split(64):
        obs, count, gt, hidden, size = [torch.as_tensor(bank[k][idx.numpy()], device=device)
                                      for k in ('obs','count','target','hidden','size')]
        pred = model(obs, count, rng)
        scale = size[:, None, :]
        dist = torch.cdist(gt*scale, pred*scale)
        miss = (dist.amin(2)*hidden).sum(1)/hidden.sum(1)
        cd = .5*(dist.amin(1).mean(1)+dist.amin(2).mean(1))
        base = torch.cdist(gt*scale, obs*scale)
        pad = torch.arange(MAX_OBS, device=device)[None] >= count[:, None]
        base = base.masked_fill(pad[:, None], float('inf')).amin(2)
        copy_error = (base*hidden).sum(1)/hidden.sum(1)
        values.append(torch.stack((cd, miss, copy_error, dist.amin(1).mean(1)), 1))
    result = torch.cat(values).mean(0)
    if not torch.isfinite(result).all():
        raise FloatingPointError('Invalid held-out reconstruction')
    return dict(zip(('chamfer_m','hidden_to_generated_m','hidden_to_observed_m','generated_to_target_m'), result.tolist()))


def fit_generator(group, bank, device, smoke=False):
    seed_all(SEED)
    model = Completion(group).to(device)
    initial = hashlib.sha256(b''.join(p.detach().cpu().numpy().tobytes() for p in model.parameters()))
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    steps = 3 if smoke else UPDATES
    arrays = [torch.as_tensor(bank[k], device=device) for k in ('obs','count','target')]
    # Independent streams keep the training order identical despite flow sampling.
    noise = torch.Generator(device=device).manual_seed(SEED+1)
    indices = np.random.RandomState(SEED).choice(np.flatnonzero(~bank['test']), (steps, PAIR_BATCH))
    digest = hashlib.sha256(indices.astype('<i8').tobytes()).hexdigest()
    log = []
    for step, ids in enumerate(torch.as_tensor(indices, device=device), 1):
        opt.zero_grad(set_to_none=True)
        loss = model.objective(*(a[ids] for a in arrays), noise)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 10., error_if_nonfinite=True)
        opt.step()
        log.append(loss.item())
        if step in (1, steps) or step % 300 == 0:
            print(group, 'generator', step, '/', steps, 'mean loss', np.mean(log[-100:]), flush=True)
    metrics = measure(model, bank, device)
    metrics.update(updates=steps, batch=PAIR_BATCH, init_hash=initial.hexdigest(), order_hash=digest,
                   parameters=sum(p.numel() for p in model.parameters()), last_loss=float(np.mean(log[-100:])))
    return model, metrics
