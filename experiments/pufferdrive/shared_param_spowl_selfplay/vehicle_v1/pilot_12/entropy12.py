"""Matched frozen 200K replay states, unchanged checkpoints. No parameter updates."""
import csv
import inspect
import sys
import torch
from direction12 import ROOT, SEED, load_model, panel


def examine(group, step, x, previous, source):
    ag, _ = load_model(ROOT / f'runs/s1/{group}/checkpoints/step-{step:08d}.pt')
    m = ag.model
    if source:
        print(inspect.getsourcefile(m.pi), m.pi.__qualname__)
    with torch.no_grad():
        z = torch.cat([m.encode(chunk.to(ag.device),None) for chunk in x.split(512)])
    layers = []
    hook = m._pi.register_forward_hook(lambda mod, inp, out: layers.append(out))
    torch.manual_seed(SEED)
    sampled,info = m.pi(z,None)
    hook.remove()
    pre = layers[0]
    greedy = pre[:,:2].tanh()
    assert torch.allclose(greedy,info['mean'])
    def mean_grad(name):
        return torch.autograd.grad(info[name].sum(),pre,retain_graph=True)[0][:,:2]
    gr,gs = mean_grad('scaled_entropy'), mean_grad('entropy')
    greedy = greedy.detach().cpu()
    out = []
    for i,key in enumerate(('accel','steer')):
        a = greedy[:,i]
        u = pre[:,i].detach()
        def rate(b):
            return float(b.float().mean()*100)
        row = dict(group=group,step=step,axis=key,n=len(a),median_abs_mu=float(u.abs().median()),
                   mu_over5_pct=rate(u.abs()>5),sat_pct=rate(a.abs()>.95),
                   pos_sat_pct=rate(a>.95),neg_sat_pct=rate(a<-.95),
                   tanh_slope_median=float((1-a*a).median()),
                   std_median=float(info['log_std'][:,i].detach().exp().median()),
                   sample_sat_pct=rate(sampled[:,i].abs()>.95),
                   scaled_grad_mean=float(gr[:,i].abs().mean()),
                   corrected_grad_mean=float(2*gs[:,i].abs().mean()),
                   exact_grad_mean=float(4*sampled[:,i].detach().abs().mean()),
                   mean_abs_change='',change_over1_pct='',opposite_saturation_pct='')
        if previous is not None:
            other=previous[:,i]
            row.update(mean_abs_change=float((a-other).abs().mean()),
                       change_over1_pct=rate((a-other).abs()>1),
                       opposite_saturation_pct=rate((a.abs()>.95)&(other.abs()>.95)&(a*other<0)))
        out.append(row)
    return greedy,out


if __name__ == '__main__':
    states = torch.cat([torch.cat([batch[k][0] for k in ('obs','condition','task_clock')],-1) for batch in panel()])
    assert states.shape == (8192,1126)
    initial, start = examine('A',200000,states,None,True)
    for arm in sys.argv[1:]:
        prev = initial
        rows = start.copy() if arm=='A' else []
        for step in (250000,300000):
            prev,batch = examine(arm,step,states,prev,False)
            rows.extend(batch)
        path = ROOT / f'runs/s1/{arm}/eval/entropy.csv'
        with path.open('x',newline='') as f:
            w = csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(path)
