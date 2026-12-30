"""P1 experiment 3. Frozen WOMD tape replay and matched three-step value queries."""
import argparse
import csv
import json
import sys
from time import monotonic

import numpy as np
import torch
from frozen import ROOT, OUT, CT, DT, environment, policy, model11, scenarios, load_model
from model11 import B_P
from model13 import tail_action
from learner12 import task_scores, safety_members, integrate12
from C_v11.readout import load_for_eval
from all_agents_env import DDR_PARAMS_PATH

sys.path.insert(0, str(ROOT.parent/'pilot_14'))
import actions as p0
model11.env._private_bridge.__globals__['BUILD'] = ROOT/'cache'
KEYS = ('model','map_id','scenario_id','track_id','group','t','h','arm')


def selected(row, handoff):
    t,h,arm = int(row['t']), int(row['h']), row['arm']
    if handoff:
        return t==0 and arm in ('G','Gmean') and h in (3,6,10,15)
    if t:
        return h==3 and arm in ('B','C','D')
    return (h in (1,3) and arm!='freq') or (h in (6,10) and arm in ('B','C','D'))


def read(path):
    with path.with_suffix('.csv').open() as f:
        return list(csv.DictReader(f))


@torch.inference_mode()
def replay(rows, a, handoff=False):
    """Replay the exact actions; after a G tape's first incident use its own Actor."""
    n = len(rows)
    env = environment(rows, directory)
    obs = np.zeros((n,90,1126),np.float32)
    r = np.zeros((n,90),np.float32)
    y = np.full(n,-1)
    end = np.zeros(n,int)
    full = np.zeros(n,int)
    live = np.ones(n,bool)
    dist = env.init_distances[:,0].copy()
    try:
        for j in range(90):
            if not live.any():
                break
            obs[live,j] = env.actor_observations()[live,0]
            post = live & (y>=0)
            if handoff and post.any():
                a[post,j] = policy(ag, obs[post,j])
            reward, event, stop, _ = p0.step(env,a[:,j],live)
            r[live,j] = reward[live]
            first = live & (y<0) & (stop | (event!=3))
            y[first], end[first] = event[first], j+1
            full[live & stop] = j+1
            live &= ~stop
    finally:
        env.close()
    assert not live.any()
    for i,row in enumerate(rows):
        assert (y[i],end[i])==(int(row['y']),int(row['end'])), (row,y[i],end[i])
        if not handoff:
            assert full[i]==int(row['full'])
    return dict(x=obs, a=a, r=r, y=y, end=end, full=full, distance=dist)


def activate(z0, z3, a, a3):
    va = tail_action(ag,z0,a,a3)
    _,gt,prob = task_scores(ag,z3,va)
    pt = safety_members(ag,z3,va,detach=True)[0].mean(0)
    return p0.q(z3,a3),gt,pt,prob[:,92:93]


def integrate(states, actions, a3, amp, before, factor):
    # Inputs end at tick <=43. No deadline can fall inside these local queries.
    steps = [(*reader(states[j],actions[j]),ag.before_deadline(states[j+1])) for j in range(3)]
    qt,gt,pt,timeout = activate(states[0],states[3],actions,a3)
    live = ag.before_deadline(states[0])
    d,g,p = integrate12(steps,live,live,lambda:(qt,gt,pt),'D')
    w = steps[0][1][:,:1]*steps[1][1][:,:1]*steps[2][1][:,:1]
    d = before + factor*d
    return dict(d=d,g=g,p=p,o=w*timeout,u=utility(d,g,p,amp),q3=qt,g3=gt,p3=pt,o3=timeout), steps


def utility(d,g,p,amp):
    return (ag.scale(d+amp*g) - lam*(p/B_P-budget))/(1+lam)


def prospective(rows, ref, t, h, given):
    """Score the known controller at the real start, even on immediate failures.

    alpha interpolates between the unmodified Actor and the intervention
    applied to that Actor's *imagined* state. No future executed actions enter.
    Only the separate G diagnostics receive a predeclared reference command tape.
    """
    n = len(t)
    out = {prefix+k:np.full(n,np.nan) for prefix in ['plan_','b_plan_','s_plan_']
           for k in ('d','g','p','o','u')}
    ix = np.flatnonzero(h<=3)
    if not len(ix):
        return out
    send = lambda v: torch.as_tensor(v,device=ag.device)
    first = send(ref['a'][ix,t[ix]])
    with torch.no_grad():
        z0 = ag.model.encode(send(ref['x'][ix,t[ix]]),None)
    amp = params['goal_weight']*np.clip((ref['distance'][ix,None]-2)/params['goal_ramp_m'],0,1)
    hold = np.zeros((len(ix),2),bool)
    mul = np.ones((len(ix),2),np.float32)
    if given is not None:
        forced = given[ix,:3].copy()
    for j,i in enumerate(ix):
        arm = rows[i]['arm']
        if arm in ('G','Gmean'):
            assert int(rows[i]['ref_end'])>=3
            if arm=='Gmean':
                forced[j] = forced[j].mean(0,dtype=float)
        elif arm in ('B','C','D'):
            hold[j] = [arm!='D',arm!='C']
        else:
            assert arm[0] in 'EF' and arm[1] in 'asb'
            mask = [arm[1]!='s',arm[1]!='a']
            mul[j,mask] = int(arm[2:])/100
            if arm[0]=='F':
                hold[j] = mask
    if given is not None:
        forced = send(forced)
    hold,mul,limit = send(hold),send(mul),send(h[ix,None])
    mu = lambda z: ag.model._pi(z)[:,:2].tanh()
    def forward(alpha):
        zs,acts = [z0],[]
        for j in range(3):
            raw = first if j==0 else mu(zs[-1])
            cmd = forced[:,j] if given is not None else (torch.where(hold,first,raw)*mul).clamp(-1,1)
            # At the two endpoints keep the exact forward value (including clipping).
            mixed = cmd if alpha is None else raw+alpha*(cmd-raw)
            a = torch.where(limit>j,mixed,raw)
            acts.append(a)
            zs.append(ag.model.next(zs[-1],a,None))
        return integrate(zs,acts,mu(zs[-1]),send(amp),0.,1.)[0]
    with torch.no_grad():
        alt = forward(None)
    alpha = torch.zeros_like(first[:,:1],requires_grad=True)
    base = forward(alpha)
    for k in ['d','g','p','o','u']:
        out['b_plan_'+k][ix] = base[k].detach().flatten().cpu().numpy()
        out['plan_'+k][ix] = alt[k].flatten().cpu().numpy()
        out['s_plan_'+k][ix] = torch.autograd.grad(base[k].sum(),alpha,retain_graph=k!='u')[0].flatten().cpu().numpy()
    return out


def predict(data, t, h):
    """For longer interventions, anchor at the real start of the LAST three actions."""
    n = len(t)
    i = np.arange(n)
    u = t + np.maximum(0,h-3)
    idx = u[:,None]+np.arange(4)
    send = lambda v: torch.as_tensor(v, device=ag.device)
    col = lambda v: send(np.asarray(v, np.float32)[:,None])
    end,full = data['end'],data['full']
    at = np.arange(90)-t[:,None]
    r = data['r']
    actual = r*np.where(at>=0,.95**at,0.)
    total = actual.sum(1)
    pre = col((actual*(np.arange(90)<u[:,None])).sum(1))
    gamma = col(.95**(u-t))
    amp = col(params['goal_weight']*np.clip((data['distance']-2)/params['goal_ramp_m'],0,1))
    out = dict(y=data['y'],end=end,full=full,R=total,
               Rcut=(actual*(np.arange(90)<end[:,None])).sum(1),
               R3=(actual*(np.arange(90)>=u[:,None]+3)).sum(1)/.95**(u+3-t))
    # Q0 sees only the first action. Its factual continuation is matched at h=1.
    with torch.no_grad():
        start = ag.model.encode(send(data['x'][i,t]),None)
        enc = ag.model.encode(send(data['x'][i[:,None],idx]),None).unbind(1)
    a0 = send(data['a'][i,t]).requires_grad_(True)
    q0 = p0.q(start,a0)
    values = {'q0':q0}
    grads = {'q0':torch.autograd.grad(q0.sum(),a0)[0]}
    tape = send(data['a'][i[:,None],idx])
    prefix = tape[:,:3].detach().requires_grad_(True)
    z = [enc[0]]
    for j in range(3):
        z.append(ag.model.next(z[-1],prefix[:,j],None))
    mu = lambda state: ag.model._pi(state)[:,:2].tanh()
    # Same executed three actions, imagined on-policy return action.
    pi, near = integrate(z,list(prefix.unbind(1)),mu(z[3]),amp,pre,gamma)
    # For single-action interventions the action gradient must propagate
    # through all three subsequent Actor decisions, not through a fixed tape.
    if (h==1).any():
        single = send(h[:,None]==1)
        zs, acts = [z[0]], []
        for j in range(3):
            a = prefix[:,j] if j==0 else torch.where(single,mu(zs[j]),prefix[:,j])
            acts.append(a)
            zs.append(ag.model.next(zs[j],a,None))
        free,_ = integrate(zs,acts,mu(zs[3]),amp,pre,gamma)
    else:
        free = pi
    for k in ['u','d','g','p']:
        grads[k] = torch.autograd.grad(free[k].sum(),prefix,retain_graph=k!='p')[0]
    with torch.no_grad():
        # Keep identical a0..a3, first replacing only the return action,
        # then the three predicted states everywhere they are read.
        wm,_ = integrate(z,list(prefix.unbind(1)),tape[:,3],amp,pre,gamma)
        real, real_steps = integrate(enc,list(prefix.unbind(1)),tape[:,3],amp,pre,gamma)
        # Defined on clean survivors only. All three observed events are then nominal.
        first3 = (actual*(np.arange(90)<u[:,None]+3)).sum(1)
        d = col(first3) + gamma*(.95**3)*real['q3']
        obs = dict(d=d,g=real['g3'],p=real['p3'],o=real['o3'],u=utility(d,real['g3'],real['p3'],amp))
        for tag, val in [('free',free), ('pi',pi), ('wm',wm), ('real',real), ('obs',obs)]:
            for k,v in val.items():
                if k.endswith('3') and tag not in ('wm','real'):
                    continue
                values[f'{tag}_{k}'] = v
        for j in range(3):
            values['zerr'+str(j+1)] = (enc[j+1][:,:512]-z[j+1][:,:512]).square().mean(1,keepdim=True)
            values['rhat'+str(j)] = near[j][0]
            values['renc'+str(j)] = real_steps[j][0]
            out['r'+str(j)] = np.where(end>u+j,r[i,u+j],np.nan)
    matrix = torch.cat(list(values.values()),1).detach().cpu().numpy()
    assert np.isfinite(matrix).all()
    for key,v in zip(values,matrix.T):
        if key=='q0':
            valid = end>t
        elif key.startswith('zerr'):
            valid = end>u+int(key[-1])
        elif key.startswith(('rhat','renc')):
            valid = end>u+int(key[-1])
        elif key.startswith('free_'):
            valid = (h==1) | (end>=u+3)
        elif key.startswith('pi_'):
            valid = end>=u+3
        elif key in ('wm_q3','real_q3'):
            valid = full>u+3
        else:
            valid = end>u+3
        out[key] = np.where(valid,v,np.nan)
    out['R3'] = np.where(full>u+3,out['R3'],np.nan)
    return out, {k:v.detach().cpu().numpy() for k,v in grads.items()}


def compare(rows, reference, branch, given):
    n = len(rows)
    t,h = np.array([(int(row['t']),int(row['h'])) for row in rows]).T
    i = np.arange(n)
    assert (reference['end']>t).all() and (branch['end']>t).all()
    assert np.array_equal(reference['x'][i,t],branch['x'][i,t])
    delta = branch['a']-reference['a']
    assert not delta[np.arange(90)<t[:,None]].any()
    a, _ = predict(branch,t,h)
    b, grad = predict(reference,t,h)
    last = np.minimum(np.minimum(a['end'],b['end']),t+h)
    change = np.where(((np.arange(90)>=t[:,None]) & (np.arange(90)<last[:,None]))[:,:,None],delta,0.)
    da = change[i[:,None],t[:,None]+np.arange(3)]
    extra = {'first':np.any(da[:,0]!=0,1).astype(int),'changed':np.any(change!=0,(1,2)).astype(int),
             'norm':np.linalg.norm(change,axis=(1,2)),'view':t+np.maximum(0,h-3)}
    extra.update(prospective(rows,reference,t,h,given))
    extra['s_q0'] = (grad['q0']*da[:,0]).sum(1)
    for k in ['d','u','g','p']:
        # Long segments have diverged by the query state, so no paired initial slope.
        extra['s_'+k] = np.where((h<=3)&np.isfinite(a['free_u'])&np.isfinite(b['free_u']),
                                 (grad[k]*da).sum((1,2)),np.nan)
    for j,row in enumerate(rows):
        rec = {key:row[key] for key in KEYS}
        rec.update(source=row.get('source',''),idx=row['idx'])
        rec.update({k:v[j] for k,v in extra.items()})
        rec.update({k:v[j] for k,v in a.items()})
        rec.update({'b_'+k:v[j] for k,v in b.items()})
        if 'R' in row:
            assert int(row['changed'])==rec['changed']
            assert abs(float(row['R'])-rec['R'])<1e-6 and abs(float(row['Rcut'])-rec['Rcut'])<1e-6
        yield rec


def run(args):
    start = monotonic()
    path = OUT/'womd'/args.model
    case = read(path)
    chosen = {row['map_id'] for row in case if selected(row,False)}
    ref = [(j,row) for j,row in enumerate(case) if row['arm']=='A' and row['map_id'] in chosen][args.start:args.stop]
    place = {row['map_id']:i for i,(_,row) in enumerate(ref)}
    assert len(place)==len(ref)>0
    folder = OUT/'value'
    folder.mkdir(parents=True,exist_ok=True)
    name = folder/f'{args.model}_{args.start:03d}'
    with np.load(path.with_suffix('.npz')) as f:
        a,r = f['a'],f['r']
    baseline = []
    for off in range(0,len(ref),args.batch):
        ids, rows = zip(*ref[off:off+args.batch])
        data = replay(rows,a[list(ids)])
        np.testing.assert_allclose(data['r'],r[list(ids)],atol=1e-6,rtol=1e-6)
        baseline.append(data)
    base = {k:np.concatenate([d[k] for d in baseline]) for k in data}
    del baseline
    writer = None
    count = 0
    with name.with_suffix('.tmp').open('w',newline='') as out:
        for handoff in ([False] if args.no_handoff else [False,True]):
            if handoff:
                path = OUT/'handoff'/args.model
                case = read(path)
                with np.load(path.with_suffix('.npz')) as f:
                    a,given = f['a'],f['ref']
            todo = [dict(row,idx=j) for j,row in enumerate(case)
                    if row['map_id'] in place and selected(row,handoff)]
            for off in range(0,len(todo),args.batch):
                rows = todo[off:off+args.batch]
                ids = [row['idx'] for row in rows]
                refids = [place[row['map_id']] for row in rows]
                data = replay(rows,a[ids],handoff)
                if handoff:
                    a[ids] = data['a']
                else:
                    np.testing.assert_allclose(data['r'],r[ids],atol=1e-6,rtol=1e-6)
                for rec in compare(rows,{k:v[refids] for k,v in base.items()},data,given[ids] if handoff else None):
                    if writer is None:
                        writer = csv.DictWriter(out,fieldnames=rec,lineterminator='\n')
                        writer.writeheader()
                    writer.writerow(rec)
                    count += 1
                if off%(args.batch*10)==0:
                    print(args.model,'handoff' if handoff else 'own',off,len(todo),monotonic()-start,flush=True)
            if handoff:
                ids = np.array([row['idx'] for row in todo],dtype=int)
                np.savez_compressed(name.with_suffix('.npz'),idx=ids,a=a[ids])
    name.with_suffix('.tmp').replace(name.with_suffix('.csv'))
    print(name,count,'pairs',len(place),'maps',monotonic()-start,'seconds')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('model',choices=['D300','C275','C300'])
    parser.add_argument('--start',type=int,default=0)
    parser.add_argument('--stop','--limit',type=int)
    parser.add_argument('--batch',type=int,default=96)
    parser.add_argument('--no-handoff',action='store_true')
    args = parser.parse_args()
    directory,_ = scenarios('dev')
    step = int(args.model[1:])*1000
    base = CT if args.model[0]=='C' else DT
    ag,ck = load_model(base/'checkpoints'/f'step-{step:08d}.pt')
    p0.ag = ag
    assert ck['gradient_updates']==step and not ag.model.training and ag.ascve==(args.model[0]=='C')
    reader = load_for_eval(ck['readout'],ag.device)
    lam,budget = (ck['pid_readings'][k] for k in ('lambda_eff','d_k'))
    params = json.loads(DDR_PARAMS_PATH.read_text())
    run(args)
