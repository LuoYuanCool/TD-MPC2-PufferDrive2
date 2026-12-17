"""Vehicle-D+ modifies only the supervision input of the joint event readout."""
from time import perf_counter
import torch
import torch.nn.functional as F
from C_v11.readout import OnlineReadout, load_for_eval


@torch.no_grad()
def aligned_targets(model, z, act, packed, rew, history):
    """Three feature sets per target, with the same *recorded* outgoing action.

    History rows -2,-1 precede window rows 0,1,2. A one-step prediction
    for target t uses a(t-1), a two-step prediction uses a(t-2),a(t-1).
    packed[t] already describes a(t)'s outcome, including its terminal event.
    """
    prev_obs, prev_a, prev_ok, continuity = history
    assert len(act) == 3 and len(z) == len(act)+1 and len(prev_obs) == 2
    terminal = packed[...,0].bool() | packed[...,3].bool() | packed[...,1].bool()
    ended = terminal | ~continuity
    valid = continuity & torch.cat((torch.ones_like(ended[:1]), ended[:-1].cumsum(0) == 0), 0)
    available = torch.cat((prev_ok, valid & ~terminal), 0)
    ok1 = valid & available[1:-1]
    ok2 = ok1 & available[:-2]
    n = ok1.float() + ok2.float()
    w = .5 / n.clamp_min(1)
    weights = torch.stack((valid.float() * torch.where(n>0, .5, 1.), ok1 * w, ok2 * w))
    # All model outputs are constants for this update. No extra model loss.
    prev_z = model.encode(prev_obs, None)
    states = torch.cat((prev_z, z[:-1]), 0)
    actions = torch.cat((prev_a, act), 0)
    states = torch.where(available[...,None], states, 0.)
    actions = torch.where(available[...,None], actions, 0.)
    rolled = model.next(states[:-1], actions[:-1], None)
    second = model.next(rolled[:-1], actions[1:-1], None)
    features = torch.stack([torch.cat((state,act),-1) for state in (z[:-1],rolled[1:],second)])
    features = torch.where((weights>0)[...,None],features,0.)
    event = 2 * (packed[...,7] != 0).long() + packed[...,0].long()
    reward = rew.squeeze(-1) - packed[...,4]
    return (features, torch.where(valid, reward, 0.), torch.where(valid, event, 0), valid, weights)


def joint_losses(read, features, reward, event, valid, weights):
    denom = valid.sum().clamp_min(1)
    truth = (reward - read.mu) / read.sd
    real_mse = (read.drive(features[0].flatten(0,1)).reshape_as(reward) - truth).square()
    logits = read.joint(features.flatten(0,2))
    ce = F.cross_entropy(logits, event.expand_as(weights).reshape(-1), reduction='none').view_as(weights)
    mse = torch.where(valid, real_mse, 0.).sum()/denom
    by_depth = (weights * ce).sum((1,2))/denom
    return mse, by_depth.sum(), by_depth.detach()


class DplusReadout(OnlineReadout):
    history = None

    def __init__(self, state, device, model):
        super().__init__(state, device)
        self.model = model

    def update(self,z,a,packed,rew):
        assert self.updates >= 100000 and self.history is not None
        if z.is_cuda:
            t0 = torch.cuda.Event(enable_timing=True)
            t0.record()
        else:
            t0 = perf_counter()
        aligned = aligned_targets(self.model,z,a,packed,rew,self.history)
        self.history = None
        self.read.requires_grad_(True)
        try:
            with torch.enable_grad():
                mse, ce, parts = joint_losses(self.read,*aligned)
                (mse+ce).backward()
                self.opt.step()
                self.opt.zero_grad(set_to_none=True)
        finally:
            self.read.requires_grad_(False)
        self.updates += 1
        if z.is_cuda:
            t1 = torch.cuda.Event(enable_timing=True)
            t1.record()
            self._events.append((t0,t1))
            if len(self._events) >= 512 and self._events[255][1].query():
                self._seconds += sum(a.elapsed_time(b) for a,b in self._events[:256]) / 1000.
                del self._events[:256]
        else:
            self._seconds += perf_counter() - t0
        weights = aligned[-1]
        return dict(rd_mse=mse.detach(),rd_ce=ce.detach(),
                    rd_real_contribution=parts[0],rd_depth1_contribution=parts[1],
                    rd_depth2_contribution=parts[2],rd_valid=aligned[-2].sum(),
                    rd_depth1_count=(weights[1]>0).sum(),rd_depth2_count=(weights[2]>0).sum())
