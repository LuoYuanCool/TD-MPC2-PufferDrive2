"""Read-only estimation of cost prediction and action gradients for C_v9."""
import argparse
import json
from pathlib import Path
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
SPEC = json.loads((ROOT / 'configs/mechanisms.json').read_text())
OUT = ROOT / 'analysis/mechanisms'
STORE = ROOT / 'artifacts/mechanisms'
GAMMA = SPEC['discount']
BATCH = 2048


def read_frames(g, step):
    path = ROOT / 'artifacts' / g / 'evaluations' / str(step) / 'first_life.npz'
    with np.load(path, allow_pickle=False) as src:
        d = {key: src[key] for key in src.files}
    tick = d['tick']
    start = tick == 0
    done = d['done']
    assert start.sum() == 1802 and len(np.unique(d['scenario_id'])) == 256
    assert np.array_equal(done, np.r_[start[1:], True])
    assert np.array_equal(done, d['reached'] | d['true_time_limit'])
    assert np.array_equal(d['cost'], d['event'] != 0)
    for key in ('scenario_id', 'track_id'):
        assert np.all(d[key][:-1][~done[:-1]] == d[key][1:][~done[:-1]])
    assert np.allclose(d['G_c'], d['cost'] + GAMMA * np.r_[d['G_c'][1:], 0.] * ~done, atol=1e-8, rtol=0)
    assert np.all((d['G_c'][d['clean_before']] > 0) == (d['pre_incident_steps'][d['clean_before']] > 0))
    return d


def strata(d):
    tick, pre, clean, dist = (d[k] for k in ('tick', 'pre_incident_steps', 'clean_before', 'start_goal_distance'))
    first = tick + pre
    cost = d['G_c']
    masks = dict(all=tick >= 0, initial=tick == 0, clean=clean, post=~clean,
                 first_event=pre == 1, prior=(pre > 1), normal=clean & (pre == 0),
                 short_mid=dist < 100, long=dist >= 100,
                 initial_short=(dist < 100) & (tick == 0), initial_long=(dist >= 100) & (tick == 0),
                 interaction=(dist < 100) & (d['nearest'] <= SPEC['near_partner_m']),
                 zero=cost == 0, positive=cost > 0, G_lt1=(cost > 0) & (cost < 1),
                 G_1_3=(cost >= 1) & (cost < 3), G_3_10=(cost >= 3) & (cost < 10),
                 tail=cost >= SPEC['tail_min'])
    for lo, hi in zip((0, 25, 50, 100, 150, 200), (25, 50, 100, 150, 200, np.inf)):
        masks[f'd{lo}_{hi}'] = (dist >= lo) & (dist < hi)
    for h in (10, 20, 30):
        masks[f'lead{h}'] = pre == h
        masks[f'matched_lead{h}'] = (pre == h) & (first >= 30)
    return masks


def values(ag, g, z, act, target=False):
    if g == 'R':
        import torch
        from cv6_model import math
        logits = ag.predictions(z, act, 'target_cost_values' if target else 'cost_values')
        q = math.two_hot_inv(logits, ag.cfg)
        if target:
            return dict(Q=q)
        bins = torch.linspace(ag.cfg.vmin, ag.cfg.vmax, ag.cfg.num_bins, device=z.device)
        inv = (logits.softmax(-1) * math.symexp(bins)).sum(-1, keepdim=True)
        return dict(Q=q, Q_alt=inv)
    from cv9_model import safety_members
    p, x, q = safety_members(ag, z, act, target=target)
    estimates = dict(P=p, Q=q)
    if g in ('B', 'D'):
        estimates['M'] = x
    return estimates


def params(g, ag):
    if g == 'R':
        denominator = 1.
    else:
        calibration = json.loads((ROOT / 'configs/calibration.json').read_text())
        denominator = calibration['b_P' if g in 'CD' else 'b_Q']
    return float(denominator), float(ag.model.lagrange_multiplier.item())


def gradient_vectors(ag, z, a, g, clean, amplitude):
    import torch
    from C_v8.cv8_model import task_scores
    a = a.detach().requires_grad_(True)
    sg, _, probs = task_scores(ag, z, a)
    pred = values(ag, g, z, a)
    # A and C have no conditional branch. For B and D the two product-rule
    # components share exactly the same head indices, action and forward pass.
    objectives = {'Q': pred['Q'].mean(0)}
    if 'P' in pred:
        objectives['P'] = pred['P'].mean(0)
    if 'M' in pred:
        p, m = pred['P'], pred['M']
        objectives.update(M=m.mean(0), partP=(m.detach()*p).mean(0), partM=(p.detach()*m).mean(0))
    objectives['task'] = -ag.scale(clean * amplitude * sg)
    vec = {key:torch.autograd.grad(t.sum(), a, retain_graph=i+1 < len(objectives))[0]
           for i,(key,t) in enumerate(objectives.items())}
    if 'M' in pred:
        torch.testing.assert_close(vec['Q'], vec['partP'] + vec['partM'], atol=2.e-5, rtol=2.e-4)
    pred = {name:x.detach().mean(0) for name,x in pred.items()}
    pred['taskP'] = probs[...,90:92].detach().sum(-1, keepdim=True)
    return pred, vec


def gradients_for_actor(ag, g, z, d, vec, denominator, lam):
    """Exact VJP for a stratum-mean objective under the deployed deterministic Actor."""
    import torch
    net = ag.model._pi
    net.requires_grad_(True)
    trainable = tuple(net.parameters())
    result = []
    for k, mask in strata(d).items():
        n = int(mask.sum())
        if not n:
            continue
        ix = torch.as_tensor(np.flatnonzero(mask), device=z.device)
        cols = list(vec)
        agg = []
        for chunk in ix.split(BATCH):
            act = ag.model.pi(z[chunk],None)[1]['mean']
            for i, name in enumerate(cols):
                grads = torch.autograd.grad(act, trainable, grad_outputs=vec[name][chunk], retain_graph=i+1<len(cols))
                grads = torch.cat([t.flatten() for t in grads])
                if len(agg) == i:
                    agg.append(grads)
                else:
                    agg[i].add_(grads)
        grads = dict(zip(cols, torch.stack(agg).cpu().double().numpy()/n))
        info = {}
        for key, v in grads.items():
            info[key+'_norm'] = np.linalg.norm(v)
        def pair(key, other):
            norm = info[key+'_norm'] * info[other+'_norm']
            info[key+'_'+other+'_cos'] = grads[key].dot(grads[other])/norm if norm > 1e-16 else np.nan
        if 'partP' in grads:
            pair('partP','partM')
            pair('partP','task')
            pair('partM','task')
            residue = np.linalg.norm(grads['Q'] - grads['partP'] - grads['partM'])
            info['identity_residual'] = residue
            if not np.allclose(grads['Q'], grads['partP'] + grads['partM'], atol=2e-5, rtol=2e-4):
                raise RuntimeError('Policy product rule mismatch')
            # Actual direct gradient components for B only. D optimizes P directly.
            for name in ('partP', 'partM'):
                info[name+'_weighted'] = info[name+'_norm'] * lam/denominator if g=='B' else 0.
        pair('Q','task')
        if 'P' in grads:
            pair('P','task')
            pair('P','Q')
        pair('active','task')
        info['normalized'] = info['active_norm']/denominator
        info['weighted'] = info['normalized']*lam
        info['actor_loss_component'] = info['weighted']/(1+lam)
        info['weighted_to_task'] = info['weighted']/info['task_norm'] if info['task_norm']>1e-10 else np.nan
        result.append(dict(subset=k,n=n,denominator=denominator,lambda_eff=lam,**info))
    net.requires_grad_(False)
    return result


def score(ag, g, d, own):
    import torch
    dev = ag.device
    ddr = json.loads((ROOT.parents[3]/'tdmpc2/envs/ddr_v1.json').read_text())
    r = json.loads((ROOT.parent/'C_v7/D/configs/resolved.json').read_text())['runtime']['native']['goal_radius']
    amp = ddr['goal_weight'] * np.clip((d['start_goal_distance']-r)/ddr['goal_ramp_m'],0,1)
    obs = d.pop('obs')
    # Native 8-d ego + 31 x 7 partner slots. Position is relative in 50 m units.
    partners = obs[:,8:225].reshape(len(obs),31,7)
    distance = np.linalg.norm(partners[...,:2],axis=-1)*50.
    d['nearest'] = np.where(partners[...,2]>0,distance,np.inf).min(axis=1)
    n = len(obs)
    def tensor(x):
        return torch.as_tensor(x, device=dev, dtype=torch.float32)
    actions = tensor(d['action'])
    cost,clean,amplitude = [tensor(x)[:,None] for x in (d['cost'],d['clean_before'],amp)]
    den, lam = params(g,ag)
    with torch.no_grad():
        z = torch.cat([ag.model.encode(tensor(obs[i:i+BATCH]),None) for i in range(0,n,BATCH)])
    # RNG stream is fresh for each panel. In matched panels next-action noise
    # has the same indices for each group and repeated stochastic TD estimate.
    torch.manual_seed(SPEC['td_seed'])
    estimates, vectors = {}, {}
    for i in range(0,n,BATCH):
        sl=slice(i,i+BATCH)
        pred,vec=gradient_vectors(ag,z[sl],actions[sl],g,clean[sl],amplitude[sl])
        for dest, src in [(estimates,pred),(vectors,vec)]:
            for k,v in src.items():
                dest.setdefault(k,[]).append(v)
    vectors = {k:torch.cat(v) for k,v in vectors.items()}
    vectors['active'] = vectors['P'] * clean if g in 'CD' else vectors['Q']
    for k,v in estimates.items():
        d[k] = torch.cat(v).flatten().cpu().numpy()
    for key, x in vectors.items():
        d['grad_'+key] = x.cpu().numpy()
    if 'M' in d:
        d['M_mix'] = np.divide(d['Q'], d['P'], out=np.full(n,np.nan), where=d['P']>0)
    d['grad_weighted'] = d['grad_active'] * (lam/den)
    with torch.no_grad():
        # Even after first accident, cumulative costs include all subsequent frames.
        # A true deadline never bootstraps. Each valid transition uses the
        # next real encoding from this vehicle and no other trajectory.
        valid = torch.as_tensor(np.flatnonzero(~d['done']), device=dev)
        y_obs, y_det, y_train = (cost.clone() for _ in range(3))
        y_sd = torch.zeros_like(cost)
        y_p = cost.clone()
        for ix in valid.split(BATCH):
            nx = z[ix+1]
            def target(a):
                return {k:v.mean(0) for k,v in values(ag,g,nx,a,target=True).items()}
            y_obs[ix] += GAMMA*target(actions[ix+1])['Q']
            draws = []
            for j in range(SPEC['td_samples']):
                a, info = ag.model.pi(nx,None)
                if not j:
                    y_det[ix] += GAMMA*target(info['mean'])['Q']
                draws.append(target(a))
            q = torch.stack([row['Q'] for row in draws])
            y_train[ix] += GAMMA*q.mean(0)
            y_sd[ix] = GAMMA*q.std(0,correction=1)
            if g!='R':
                y_p[ix] += (1.-cost[ix])*torch.stack([row['P'] for row in draws]).mean(0)
        for key,x in [('Y_obs',y_obs),('Y_pi',y_det),('Y_train',y_train),('Y_sd',y_sd)]:
            d[key] = x.flatten().cpu().numpy()
        if g!='R':
            d['Y_p'] = y_p.flatten().cpu().numpy()
        # Open-loop prediction uses the exact observed action prefix without
        # crossing vehicle boundaries. Score the same recorded action at the endpoint.
        for h in (1,2,3):
            ix = torch.as_tensor(np.flatnonzero(d['tick']>=h),device=dev)
            q_open = torch.full_like(cost,torch.nan)
            p_open = torch.full_like(cost,torch.nan)
            for end in ix.split(BATCH):
                zh = z[end-h]
                for j in range(h,0,-1):
                    zh = ag.model.next(zh,actions[end-j],None)
                v = values(ag,g,zh,actions[end])
                q_open[end] = v['Q'].mean(0)
                if g!='R':
                    p_open[end] = v['P'].mean(0)
            d[f'Q_hat{h}'] = q_open.flatten().cpu().numpy()
            if g!='R':
                d[f'P_hat{h}'] = p_open.flatten().cpu().numpy()
    if own:
        return gradients_for_actor(ag,g,z,d,vectors,den,lam)


def output(g, step, panel):
    return STORE/f'{g}_{step}_{panel}.npz'


def run(g, step):
    from evaluate import load_agent
    from common_sp import EVAL_SEED, enforce_strict_fp32
    from tempfile import TemporaryDirectory
    import pandas as pd
    start = time.monotonic()
    enforce_strict_fp32(EVAL_SEED,label=f'C_v9/mechanisms/{g}/{step}')
    ag, _ = load_agent(g,step)
    ag.model.eval().requires_grad_(False)
    STORE.mkdir(exist_ok=True, parents=True)
    for panel in (('own',) if g=='R' else ('own','R')):
        dst = output(g, step, panel)
        if dst.is_file():
            continue
        data = read_frames(g,step) if panel=='own' else read_frames('R',300000)
        actor = score(ag,g,data,panel=='own')
        with TemporaryDirectory(dir=STORE) as tmp:
            if actor:
                apath=f'{g}_{step}_actor.csv'
                pd.DataFrame(actor).to_csv(Path(tmp)/apath,index=False)
                (Path(tmp)/apath).replace(STORE/apath)
            temp = Path(tmp)/dst.name
            np.savez(temp,**data)
            temp.replace(dst)
        print(f'{g}@{step} {panel}   {len(data["Q"]):,} states, {time.monotonic()-start:.1f}s elapsed',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group',choices=SPEC['models'])
    parser.add_argument('--step',type=int,choices=SPEC['steps'])
    parser.add_argument('--report',action='store_true')
    args=parser.parse_args()
    if args.report:
        from mechanism_stats import summarize
        summarize()
    elif args.group and args.step and (args.group!='R' or args.step==300000):
        run(args.group,args.step)
    else:
        parser.error('Specify --group and --step, or --report')
