"""P1 experiment 4. Frozen gradients in ascent convention, no optimizer calls.
replay: P0's first 16 batches of self-play first-life windows, same policy noise.
dev: WOMD initial windows, same stochastic RL objective, 16 noise draws on fixed maps.
demo: I909 final weights scored on its last 16 actual supervised batches.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector as vector

ROOT = Path(__file__).resolve().parent
P0 = ROOT.parent / 'pilot_14/out'
norms, pairs, local = [], [], []


def rows(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def compare(batch, label, a, b):
    dot = float(a @ b)
    norm = float(a.norm()*b.norm())
    pairs.append(dict(batch=batch, pair=label, dot=dot, cos=dot/norm if norm else None,
                      negative=int(dot < 0) if norm else None))


def gradient(y, params, batch, group, component, n):
    g = torch.autograd.grad(y, params, retain_graph=True)
    v = vector(g)
    # Last two tensors are the final linear layer, including the unused std rows for I.
    norms.append(dict(batch=batch, group=group, component=component, valid=n,
                      norm=float(v.norm()), output_norm=float(vector(g[-2:]).norm())))
    return v


def demo():
    folder = ROOT.parent / 'pilot_10_retention'
    sys.path.insert(0, str(folder))
    from core09 import get, mu
    ck = get(folder/'I909/actor.pt')
    cache = get(folder/'data/cache.pt')
    assert ck['step'] == 2560 and ck['parent_id'] == cache['parent_id']
    w = {k:v.clone().requires_grad_() for k,v in ck['head'].items()}
    assert list(w)[-2:] == ['_pi.2.weight','_pi.2.bias']
    pool = [get(folder/arm/f'data{i}.pt') for arm,n in [('G909',3),('I909',6)] for i in range(n)]
    r, t = (torch.cat([u[k] for u in pool]) for k in ['priority','target'])
    z, a = pool[-1]['demo'], pool[-1]['act']
    for step in range(2545, 2545+count):
        # fit10.update draws reference indices first, then demonstrations and priority.
        rng = np.random.default_rng(909*100000 + step)
        j = rng.integers(len(cache['ref']), size=64)
        i = rng.integers(len(z), size=64)
        q = rng.integers(len(r), size=16)
        x = torch.cat((z[i], r[q], cache['ref'][j[16:]]))
        target = torch.cat((a[i], t[q], cache['ref_act'][j[16:]]))
        raw = mu(x,w)
        score = -torch.nn.functional.binary_cross_entropy_with_logits(
            2*raw,(target+1)/2,reduction='none').mean(1)
        d,b = score.split(64)
        parts = dict(demo=d.mean()/33, keep=32*b.mean()/33, total=(d.mean()+32*b.mean())/33)
        v = {k:gradient(y, list(w.values()), step, 'all', k, 128 if k=='total' else 64)
             for k,y in parts.items()}
        torch.testing.assert_close(v['demo']+v['keep'], v['total'], atol=1e-7, rtol=1e-4)
        compare(step, 'demo_keep', v['demo'], v['keep'])
        compare(step, 'demo_total', v['demo'], v['total'])
        compare(step, 'keep_total', v['keep'], v['total'])
        # BCE uses logits directly. The deterministic tanh action is NOT a loss input.
        gm = torch.autograd.grad(parts['total'], raw)[0]
        save_local(step, np.r_[i,q,j[16:]], raw, gm)


def save_local(batch, ids, mu, gm, a=None, ga=None):
    # [4,B,2] for the four real decision nodes, [128,2] for supervised examples.
    values = dict(mu=mu, policy=mu.tanh(), d_mu=gm)
    if a is not None:
        values.update(sample=a,d_sample=ga)
    x = torch.cat(list(values.values()),-1).detach().cpu().numpy()
    assert np.isfinite(x).all()
    local.append(dict(batch=batch, ids=np.asarray(ids), values=x))


def replay_batch(state, starts, pack):
    from tensordict import TensorDict
    f, cap = state['fields'], state['capacity']
    idx = torch.as_tensor((starts[None,:]+np.arange(4)[:,None]) % cap)
    # Field gathering copies sampled rows only. No restore, insertion, or sampler mutation.
    td = TensorDict({k:v[idx] for k,v in f.items()}, batch_size=idx.shape)
    obs, _, _, pk, _ = pack._prepare_batch(td)
    episode = td['episode'].reshape(4,-1).numpy()
    assert (episode == episode[0]).all()
    age = np.rint(90*(1-td['task_clock'][0,:,0].numpy())).astype(int)
    init = starts-age
    present = init >= max(0,state['total_rows']-cap)
    ix = init[present] % cap
    assert (f['episode'][ix].view(-1).numpy() == episode[0,present]).all()
    assert (f['task_clock'][ix,0] == 1).all()
    # drive_observed_all.h stores ego-frame goal xy with scale .005.
    xy = np.full((len(starts),2),np.nan)
    xy[present] = f['obs'][ix,:2].numpy()
    distance = np.linalg.norm(xy, axis=1)*200
    bearing = np.degrees(np.arctan2(xy[:,1],xy[:,0]))
    big = np.abs(bearing)>=25
    short = distance<100
    groups = dict(turn=short & big, small=short & ~big, long=distance>=100)
    ids = np.stack([td['map_id'][0].reshape(-1).numpy(), episode[0], starts, age],axis=-1)
    return obs,pk,groups,ids


def development(name):
    from frozen import environment, scenarios
    from all_agents_env import DDR_PARAMS_PATH
    ddr = json.loads(DDR_PARAMS_PATH.read_text())
    directory,_ = scenarios('dev')
    key = lambda r: (r['map_id'],r['scenario_id'],r['track_id'])
    labels = {key(r): r for r in rows(ROOT/'history_dev.csv')}
    file = ROOT/'out/womd'/name
    cases = rows(file.with_suffix('.csv'))
    base = cases[:768]
    assert all(r['arm']=='A' for r in base)
    assert len(base) == len(labels) == 768 and {key(r) for r in base} == set(labels)
    # Require three real transitions, as for legal replay starts. Incidents alone
    # do not end the process objective; masks below come from the native replay.
    use = [i for i,r in enumerate(base) if int(r['full'])>=3]
    with np.load(file.with_suffix('.npz')) as data:
        tape = data['a'][use,:3]
    base = [base[i] for i in use]
    n = len(use)
    x = np.empty((4,n,1126),np.float32)
    packed = np.zeros((3,n,9),np.float32)
    for lo in range(0,n,48):
        sl = slice(lo,lo+48)
        rr = base[sl]
        env = environment(rr,directory)
        try:
            live = np.ones(len(rr),bool)
            clean = live.copy()
            m = ddr['goal_weight']*np.clip((env.init_distances[:,0]-env.cfg['goal_radius'])/ddr['goal_ramp_m'],0,1)
            x[0,sl] = env.actor_observations()[:,0]
            for t in range(3):
                y = env.step_all_agents(tape[sl,t,None,:],live)
                event = y['events'][:,0]
                after = clean & (event==0)
                packed[t,sl] = np.stack([y['reached'][:,0],y['truncated'][:,0],event!=0,
                    y['time_limit'][:,0],y['reward_terms']['goal'][:,0],clean,m,event,after],-1)
                clean = after
                np.testing.assert_array_equal(y['reached'][:,0], [int(r['full'])==t+1 for r in rr])
                x[t+1,sl] = env.actor_observations()[:,0]
        finally:
            env.close()
    outcomes = np.array([[int(labels[key(r)][k]) for k in ['A','I909','I910','I911','D300','C275','C300']] for r in base])
    np.testing.assert_array_equal(outcomes[:,4 if name=='D300' else 6], [int(r['y']) for r in base])
    stable, hard = (outcomes==0).all(1), (outcomes!=0).all(1)
    turn = np.array([r['group']=='turn' for r in base])
    return torch.from_numpy(x),torch.from_numpy(packed),dict(
        stable7=stable, hard7=hard, stable_turn=stable & turn, hard_turn=hard & turn),np.array([int(r['map_id']) for r in base])


def diagnose(learner, data, batch, rng, expected):
    from learner12 import masked_mean
    ag = learner.agent
    mdl = ag.model
    obs, pk, groups, ids = data
    pk = pk.to(ag.device)
    mdl.eval()
    with torch.no_grad():
        z = mdl.encode(obs.to(ag.device),None)
    mdl.train()
    mdl.target_task_values.eval()
    mdl.target_cost_values.eval()
    raw = []
    hook = mdl._pi.register_forward_hook(lambda module,inputs,out: raw.append(out))
    torch.cuda.set_rng_state(torch.as_tensor(rng), ag.device)
    try:
        (r,c),_,(drive,goal,risk),extra,_ = learner.objectives(z,pk,update_scale=False)
    finally:
        hook.remove()
    valid,a,info = extra[:3]
    assert len(raw) == 4
    lam = learner.pid.readings['lambda_eff']
    score = -(r+lam*(c-learner.pid.readings['d_k']))/(1+lam)
    params = learner.pi_params
    da,dr,*dp = torch.autograd.grad(score, (a,raw[0],*params),retain_graph=True)
    g = vector(dp)
    mu = raw[0][...,:2]
    torch.testing.assert_close(mu.tanh(),info['mean'])
    torch.testing.assert_close(dr[...,:2], da*(1-a.square()), atol=1e-7,rtol=1e-4)
    save_local(batch, ids, mu, dr[...,:2], a, da)
    local[-1].update(valid=valid.squeeze(-1).cpu().numpy(), **groups)
    groups = dict(all=np.ones(len(ids),bool), **groups)
    contributions = {}
    for group, flag in groups.items():
        # Keep original full-batch denominators. Group norms depend on occurrence count.
        mask = torch.as_tensor(flag[None,:,None], device=ag.device)
        n = int((valid & mask).sum())
        def weighted(x):
            return (masked_mean(x*mask,valid,(1,2))*learner._rho_pi).mean()/(1+lam)
        parts = dict(drive=weighted(ag.scale(drive)), goal=weighted(ag.scale(pk[:1,:,6:7]*goal)),
                     risk=-lam*masked_mean(risk*mask,valid)/learner.pid.scale/(1+lam),
                     entropy=weighted(ag.cfg.entropy_coef*info['scaled_entropy']))
        v = {k:gradient(y,params,batch,group,k,n) for k,y in parts.items()}
        v['total'] = gradient(score if group=='all' else sum(parts.values()), params,batch,group,'total',n)
        if group=='all':
            err = float((sum(v[k] for k in parts)-g).norm()/g.norm())
            assert err < 1e-4 and torch.isfinite(g).all(), err
            if expected is not None:
                np.testing.assert_allclose(float(g.norm()),expected,rtol=1e-4)
            print(batch, 'norm',float(g.norm()),'sum_rel_error',err)
        compare(batch,group+'_goal_drive',v['goal'],v['drive'])
        compare(batch,group+'_goal_risk',v['goal'],v['risk'])
        contributions[group] = v['total']
    v = contributions
    if expected is not None:
        compare(batch,'turn_small',v['turn'],v['small'])
        compare(batch,'long_short',v['long'],v['turn']+v['small'])
    else:
        compare(batch,'stable7_hard7',v['stable7'],v['hard7'])
        compare(batch,'stable_turn_hard_turn',v['stable_turn'],v['hard_turn'])


def rl(name, replay):
    os.environ['P11_WOMD'] = '0' if replay else '1'
    from frozen import load_model, DT, CT
    from model11 import cv12_model
    from learner12 import Learner12
    from learner13 import Learner13
    from C_v11.readout import load_for_eval
    torch.cuda.set_per_process_memory_fraction(.065)
    ag,state = load_model((DT if name=='D300' else CT)/'checkpoints/resume.pt')
    cls = Learner12 if name=='D300' else Learner13
    # Only the read function is needed. No online optimizer is restored or invoked.
    reader = SimpleNamespace(read=load_for_eval(state['readout'],ag.device))
    learner = cls(ag,state['calibration'],state['spec'],reader)
    learner.load_state_dict(state['learner'])
    assert state['gradient_updates']==300000 and learner.pid.readings['lambda_eff']==state['pid_readings']['lambda_eff']
    assert [id(p) for p in learner.pi_params] == [id(p) for p in ag.model._pi.parameters()]
    versions = [p._version for p in ag.model.parameters()]
    if replay:
        # Shared D/C packer. The extra C history columns are used by Critic training only.
        pack = cv12_model.Replay(ag.cfg,200000,90,'fixed_length',device='cpu')
        prior = {int(r['batch']): float(r['norm']) for r in rows(P0/name/'components.csv')
                 if r['subset']=='all' and r['component']=='total'}
    else:
        fixed = development(name)
    with np.load(P0/name/'stream0.npz') as stream:
        for i,(ix,rng) in enumerate(zip(stream['indices'][:count],stream['rng'][:count])):
            data = replay_batch(state['replay'],ix,pack) if replay else fixed
            diagnose(learner,data,i,rng,prior[i] if replay else None)
    assert versions == [p._version for p in ag.model.parameters()]
    assert float(ag.scale.value)==float(state['scale']['value'])


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('model',choices=['D300','C300','I909'])
    p.add_argument('source',choices=['replay','dev','demo'])
    p.add_argument('--smoke',action='store_true')
    args = p.parse_args()
    count = 1 if args.smoke else 16
    assert (args.model=='I909') == (args.source=='demo')
    if args.source=='demo':
        demo()
    else:
        rl(args.model,args.source=='replay')
    dest = ROOT/'out'/('gradient_smoke' if args.smoke else 'gradient')
    dest.mkdir(exist_ok=True)
    prefix = f'{args.model}_{args.source}'
    for suffix, data in [('norms',norms),('pairs',pairs)]:
        with (dest/f'{prefix}_{suffix}.csv').open('w',newline='') as f:
            writer = csv.DictWriter(f,list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    assert len(local)==count
    variables = ['mu','policy','d_mu']
    if args.source!='demo':
        variables += ['sample','d_sample']
    columns = [f'{k}_{d}' for k in variables for d in ['accel','steer']]
    np.savez_compressed(dest/f'{prefix}.npz',columns=columns,
                        **{k:np.stack([a[k] for a in local]) for k in local[0]})
