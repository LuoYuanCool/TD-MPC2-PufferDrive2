"""Evaluate frozen local and tail gradients against actual, paired, native first-life branches."""
from pathlib import Path
import sys

import numpy as np
import torch
from interventions import (BATCH, CACHE, PROTOCOL, EVAL_SEED, Branches, read, load, costs,
                           atomic_torch_save, task_scores)

METHODS = {'G1':0, 'G2':1, 'G3':3, 'segment':0}
REPEATS = PROTOCOL['random_repeats']
ARMS = ('base','pos','neg') + tuple(f'rand{k}' for k in range(REPEATS))
STAT_FIELDS = ('score','safe','success','collision','offroad','timeout','cost','first_cost','steps','decisive')


def tail(agent,z,a,h):
    for _ in range(h):
        z = agent.model.next(z,a,None)
        a = agent.model.pi(z,None)[1]['mean']
    return .99**h * task_scores(agent,z,a)[0]


def derivative(agent,z,a,h=0):
    a = a.detach().requires_grad_(True)
    gradient, = torch.autograd.grad(tail(agent,z,a,h).sum(),a)
    if not torch.isfinite(gradient).all():
        raise FloatingPointError('Nonfinite action gradient')
    return gradient


def angles(rows,steps):
    """Pre-drawn orientation stream, including rejection proposals near the action boundary."""
    seeds = [[EVAL_SEED,r['map_id'],r['agent_slot'],{'start':0,'D275':275,'D300':300}[r['source']]]
             for r in rows]
    return np.array([[[np.random.default_rng(seed+[rep,t]).uniform(0,2*np.pi,128)
                       for rep in range(REPEATS)] for t in range(steps)] for seed in seeds])


def matched(base,grad,angles):
    """Compute matched L2 steps without clipping the gradient direction at a box face."""
    x = base.astype(float)
    norm = np.linalg.norm(grad.astype(float),axis=-1)
    d = grad.astype(float)/np.where(norm>0,norm,1)[...,None]
    caps = []
    for u in (d,-d):
        bounds = np.divide(1-np.sign(u)*x,abs(u),out=np.full_like(x,np.inf),where=u!=0)
        caps.append(np.where(norm>0,np.minimum(bounds.min(-1),PROTOCOL['step_l2']),0.))
    plus,minus = caps
    eps = PROTOCOL['min_radius']
    both = np.minimum(plus,minus)
    radius = np.where(both>=eps,both,np.maximum(plus,minus))
    radius = np.where(radius>=eps,radius,0.)
    pos,neg = np.where(plus>=eps,radius,0.),np.where(minus>=eps,radius,0.)
    y = [x,x+pos[...,None]*d,x-neg[...,None]*d]
    for t in range(REPEATS):
        theta = angles[...,t,:]
        unit = np.stack([np.cos(theta),np.sin(theta)],-1)
        proposals = x[...,None,:] + radius[...,None,None]*unit
        ok = (abs(proposals)<=1).all(-1)
        if not ok.any(-1).all():
            raise RuntimeError('Failed to generate a matched random direction')
        y.append(np.take_along_axis(proposals,ok.argmax(-1)[...,None,None],axis=-2).squeeze(-2))
    acts = np.stack(y,axis=1).astype(np.float32)
    delta = np.linalg.norm(acts.astype(float)-x[:,None],axis=-1)
    target = np.stack([np.zeros_like(pos),pos,neg]+[radius]*REPEATS,1)
    if not ((abs(acts)<=1).all() and np.allclose(delta,target,rtol=0,atol=1.e-7)):
        raise ValueError('A perturbation escaped the action box or changed radius')
    return dict(acts=acts,delta=delta,grad=grad,cap_pos=plus,cap_neg=minus)


def small_result(out):
    return {k:out[k] for k in STAT_FIELDS}


def simulate_named(br,background,action,seen):
    """One result per exact action. Reuse duplicates, including between C and D."""
    enabled = np.ones(len(action),bool)
    pairs = []
    for x,previous in seen:
        same = (action==x).all(-1)
        if same.any():
            pairs.append((same,previous))
            enabled &= ~same
    if enabled.any():
        result = small_result(br.roll(background,prefix=action[:,None,:],enabled=enabled))
    else:
        result = {k:np.empty_like(v) for k,v in seen[-1][1].items()}
    for same,previous in pairs:
        for key in result:
            result[key][same] = previous[key][same]
    seen.append((action,result))
    return result


def probe_batch(br,agents,name,earlier=None):
    """No training. Fork only the target, retaining ordinary fleet dynamics after each prefix."""
    model = agents[name]
    suffix = agents['D275']
    previous = [] if earlier is None else list(earlier['candidates'].values())
    observations = torch.as_tensor(br.obs, device=model.device)
    candidates = {}
    for key,ag in agents.items():
        if earlier is not None and key in earlier['candidates']:
            continue
        with torch.no_grad():
            z = ag.model.encode(observations,None)
            a = ag.model.pi(z,None)[1]['mean'].cpu().numpy()
        candidates[key] = (a,simulate_named(br,suffix,a,previous))

    # Three-action intervention follows the anchor Actor for the whole unperturbed prefix.
    control = br.roll(suffix,model,first_n=3,trace=True)
    probes = {}
    noise = angles(br.rows,3)
    for label,h in METHODS.items():
        segment = label=='segment'
        acts = control['actions'] if segment else candidates[name][0][:,None,:]
        obs = control['obs'] if segment else br.obs[:,None,:]
        steps = acts.shape[1]
        z = model.model.encode(torch.as_tensor(obs,device=model.device).flatten(0,1),None)
        a = torch.as_tensor(acts,device=model.device).flatten(0,1)
        grad = derivative(model,z,a,h).reshape(acts.shape).cpu().numpy()
        row = probes[label] = matched(acts,grad,noise[:,:steps])
        sims = []
        for j,arm in enumerate(ARMS):
            seq = row['acts'][:,j]
            if j==0:
                out = small_result(control) if segment else candidates[name][1]
            elif segment:
                out = small_result(br.roll(suffix,prefix=seq))
            else:
                x = seq[:,0]
                out = simulate_named(br,suffix,x,previous)
                candidates[name+'_'+label+'_'+arm] = (x,out)
            sims.append(out)
        row['outcomes'] = {k:np.stack([out[k] for out in sims],axis=1) for k in STAT_FIELDS}
        with torch.no_grad():
            inputs = torch.as_tensor(row['acts'],device=model.device)
            zz = z.view(len(inputs),steps,-1)[:,None].expand(-1,len(ARMS),-1,-1).flatten(0,2)
            actions = inputs.flatten(0,2)
            # Segment predictions describe local surrogate changes at the baseline states only.
            row['pred'] = tail(model,zz,actions,h).view(len(inputs),len(ARMS),steps).cpu().numpy()
            row['instant_task'] = task_scores(model,zz,actions)[0].view(len(inputs),len(ARMS),steps).cpu().numpy()
    return dict(probes=probes,candidates=candidates)


def score(agent,z,a):
    """All five heads decoded independently before averaging. Derivatives on real or matched latent."""
    z = z.repeat_interleave(a.size(1),dim=0)
    flat = a.flatten(0,1)
    with torch.no_grad():
        s,p,_ = task_scores(agent,z,flat)
        c = costs(agent,z,flat)
    g = derivative(agent,z,flat)
    y = torch.cat([s,p,c,g],dim=-1)
    if not torch.isfinite(y).all():
        raise FloatingPointError('Nonfinite prediction')
    return y.reshape(*a.shape[:-1],-1).cpu().numpy()


def forecast(br,records,agents,d,c):
    """Score each deduplicated first action on every agent before any action comparison."""
    candidates = {**d['candidates'],**c['candidates']}
    data = {k:np.stack([r[1][k] for r in candidates.values()],1) for k in STAT_FIELDS}
    device = agents['D275'].device
    selected = np.array([bool(r['tick']) for r in br.rows])
    obs = torch.tensor(br.obs,device=device)
    actions = torch.tensor(np.stack([r[0] for r in candidates.values()],axis=1),device=device)
    starts = actions.size(1)
    labels = list(candidates)
    # Match the exact native t40 state/action from its own history. No resimulation label from
    # another state or driver is used here. This arm is excluded from the common ranking.
    own_action = np.stack([tr['act'] for _,_,tr in records])
    if selected.any():
        actions = torch.cat([actions,torch.tensor(own_action[:,None],device=device)],1)
        prior_obs = torch.tensor(np.stack([tr['prior_obs'] for _,_,tr in records]),device=device)
        prior_act = torch.tensor(np.stack([tr['prior_act'] for _,_,tr in records]),device=device)
        source = agents[br.rows[0]['source']]
        own_outcome = small_result(br.roll(source,fixed_first=True))
    else:
        own_outcome = None
    predictions = {}
    tails = {}
    for name,ag in agents.items():
        z = ag.model.encode(obs,None)
        pred = [score(ag,z,actions)]
        if selected.any() and name in ('D275','D300','R300','B300','C300'):
            for h in range(1,4):
                previous = ag.model.encode(prior_obs[:,-h],None)
                for k in range(-h,0):
                    previous = ag.model.next(previous,prior_act[:,k],None)
                pred.append(score(ag,previous,actions))
        predictions[name] = np.stack(pred,axis=1)
        if name in ('D300','C300'):
            with torch.no_grad():
                expanded = z.repeat_interleave(starts,dim=0)
                act = actions[:,:starts].flatten(0,1)
                tails[name] = np.stack([tail(ag,expanded,act,h).view(len(obs),starts).cpu().numpy()
                                        for h in (0,1,3)],axis=1)
    return dict(arm=labels,actions=actions.cpu().numpy(),pred=predictions,real=data,own=own_outcome,
                snapshots=np.array([r['snapshot'] for r in br.rows]),tails=tails)


def chunks(records):
    for source in ('start','D275','D300'):
        subset = [r for r in records if r[0]['source']==source]
        for k in range(0,len(subset),BATCH):
            yield subset[k:k+BATCH]


def analyze(stage):
    records = read(CACHE/'snapshots.pt')
    names = PROTOCOL['anchors']
    keys = names[:4] if stage=='d0' else names
    agents = {k:load(k) for k in keys}
    for subset in chunks(records):
        k = subset[0][0]['snapshot']
        dest = CACHE/f'{stage}_{k}.pt'
        scores = CACHE/f'scores_{k}.pt'
        if dest.exists() and (stage=='d0' or scores.exists()):
            continue
        br = Branches(agents['D275'].cfg,subset)
        try:
            if stage=='d0':
                atomic_torch_save(probe_batch(br,agents,'D300'),dest)
            else:
                d = read(CACHE/f'd0_{k}.pt')
                if not dest.exists():
                    atomic_torch_save(probe_batch(br,agents,'C300',earlier=d),dest)
                atomic_torch_save(forecast(br,subset,agents,d,read(dest)),scores)
        finally:
            br.env.close()
        print(f'{stage} T5/T6 paired native interventions {k+len(subset)}/{len(records)}',flush=True)
