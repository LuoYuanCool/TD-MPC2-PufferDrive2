"""CPU-only M2. One immutable checkpoint at a time, isolated RNG and Adam copies."""
from pathlib import Path
from copy import deepcopy
import gc
import math
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

OUT = Path(__file__).resolve().parent
ROOT = Path('/home/liangshuang/tdmpc2/experiments/pufferdrive/shared_param_spowl_selfplay/C_v12')
from base import inputs
import network as net
import tail
from network import math as tm

SEED, BATCHES, WEAK = 1213, 32, 1e-7
MODELS = [('D1',300000), ('D1',200000), ('D1',100000), ('B1',300000), ('R1',300000)]
AXES = ('accel','steer')
M2 = OUT/'m2'
M2.mkdir(exist_ok=True)


def _save(df, path):
    p = path.with_suffix('.part')
    df.to_csv(p, index=False, float_format='%.11g')
    p.replace(path)


def _meta(group, step, source):
    return dict(experiment='C_v12',model=group,method=group[0],seed=int(group[1]),step=step,source=source)


def _load(group,step):
    saved = torch.load(ROOT/group/'checkpoints'/f'resume-{step:08d}.pt', mmap=True,
                       map_location='cpu',weights_only=False)
    assert (saved['experiment'],saved['group'],saved['gradient_updates'],saved['spec']['seed']) == (
        'C_v12',group,step,int(group[1]))
    assert saved['spec']['horizon']==3 and saved['runtime']['algorithm']['batch_size']==256
    if step<=100000:
        assert not saved['pid_readings']['lambda_eff']
    return (*net.build(saved),saved)


def _indices(r):
    """C_v4.replay._sample_starts. Include valid windows in a partial oldest span."""
    starts, n = np.array(r['spans'],dtype=np.int64).T
    end = starts+n
    assert np.all(end <= r['total_rows']) and r['recent_rows']==200000
    rng = np.random.default_rng(SEED)
    both = []
    for width in [r['capacity'],r['recent_rows']]:
        left = np.maximum(starts,r['total_rows']-width)
        elig = np.flatnonzero(end - left >= 4)
        i = elig[rng.integers(len(elig),size=(BATCHES,128))]
        both.append(left[i]+rng.integers(0,end[i]-left[i]-3))
    return np.hstack(both)[:,None,:]+np.arange(4)[None,:,None]


def _policy(model,z,eps):
    mu,raw = model._pi(z).chunk(2,-1)
    ls = tm.log_std(raw,model.log_std_min,model.log_std_dif)
    u = mu + ls.exp()*eps
    if not u.requires_grad:
        u = u.detach().requires_grad_()
    a = u.tanh()
    return mu,ls,u,a


def _path(ag,read,z,valid,clean,amplitude,tape,full,reward):
    """Shared reparameterizations. Only stop successors lose their input derivative."""
    u = (valid.flatten() & ag.before_deadline(z).flatten()).float()[:,None]
    w = u*clean.reshape(-1,1)
    drive = goal = risk = torch.zeros_like(w)
    actions,us,rw,pw = [],[],[],[]
    for h,eps in enumerate(tape):
        mu,ls,pre,a = _policy(ag.model,z,eps)
        if h==0:
            root = (mu,ls)
        actions.append(a)
        us.append(pre)
        rw.append((u>0).flatten())
        pw.append((w>0).flatten())
        if h == len(tape)-1:
            if reward:
                q = ag.model.Q(z,a,None,return_type='avg',detach=True)
                sg = net.task_scores(ag,z,a)[0]
                drive = drive + .95**h*u*q
                goal = goal + .99**h*w*sg
            p = net.safety_members(ag,z,a,detach=True)[0].mean(0)
            risk = risk + w*p
            break
        r,e = read(z,a)
        pn,pg,pc,pb = e.split(1,-1)
        drive = drive + .95**h*u*r
        goal = goal + .99**h*w*pg
        risk = risk + w*(pc+pb)
        nz = ag.model.next(z,a,None)
        if not full:
            nz = nz.detach()
        alive = ag.before_deadline(nz)
        u = u * (pn+pc) * alive
        w = w * pn * alive
        z = torch.where(alive,nz,0.)
    return dict(R=ag.scale(drive+amplitude.reshape(-1,1)*goal),P=risk,rw=rw,pw=pw,
                a=actions,u=us,root=root)


def _derivatives(x, p, params, weight, masks, dest, name):
    """VJP for true batch reductions. Undo only the row's averaging factor in diagnostics."""
    inputs = p['a']+p['u']
    g = torch.autograd.grad((x.flatten()*weight).sum(),(*inputs,*params),retain_graph=True)
    n = len(p['a'])
    denom = torch.where(weight>0,weight,1.)[:,None]
    for j in range(n):
        da,du = g[j]/denom,g[n+j]/denom
        a = p['a'][j].detach()
        err = (du-(1-a.square())*da).abs()
        torch.testing.assert_close(du,(1-a.square())*da,rtol=1e-4,atol=1e-6)
        assert torch.isfinite(da).all() and torch.isfinite(du).all()
        dest[name,j] = torch.cat((a,da,du,p['u'][j].detach(),err,masks[j][:,None]),1).numpy()
    actor = torch.cat([v.flatten() for v in g[2*n:]]) if params else None
    return actor,tuple(g[:n])


def _entropy(ag,p,eps,weight,params,valid,dest):
    mu,ls = p['root']
    a,u = p['a'][0],p['u'][0]
    logN = tm.gaussian_logprob(eps,ls)
    dim = eps.shape[-1]
    # Same algebra, including the native 1e-6 and 1e-8, as WorldModel.pi.
    squashed = logN - torch.log(F.relu(1-a.square())+1e-6).sum(-1,keepdim=True)
    original = -squashed * ((logN * dim) / (squashed + 1e-8))
    log_jac = 2*(math.log(2)-u-F.softplus(-2*u))
    corrected = -(logN-log_jac.sum(-1,keepdim=True))*dim
    out = {}
    for key,ent in [('entropy',original),('squashed',corrected)]:
        g = torch.autograd.grad((ent.flatten()*weight).sum(),(mu,ls,u,*params),retain_graph=True)
        den = torch.where(weight>0,weight,1.)[:,None]
        dm,ds,du = (t/den for t in g[:3])
        if key=='squashed':
            torch.testing.assert_close(dm[valid],(-2*dim*a.detach())[valid],rtol=1e-4,atol=3e-6)
            torch.testing.assert_close(ds[valid],(dim-2*dim*a.detach()*eps*ls.detach().exp())[valid],
                                       rtol=1e-4,atol=2e-5)
        out[key] = torch.cat([v.flatten() for v in g[3:]])*ag.cfg.entropy_coef
        dest[key] = torch.cat([dm,ds,du,ent.detach(),valid[:,None]],1).numpy()
    return out


def _measure(ag,read,s,z,valid,clean,amp,proxy):
    z = z.detach()
    lam = s['pid_readings']['lambda_eff']
    bp = s['calibration']['b_P']
    H = s['spec']['imagine_h']
    assert (H==0)==(read is None)
    params = tuple(ag.model._pi.parameters()) if proxy else ()
    noise = torch.randn if proxy else torch.zeros
    tape = [noise(len(z),2) for _ in range(H+1)]
    wr = (ag.cfg.rho**torch.arange(len(valid)) / valid.sum(1).clamp_min(1) / len(valid))[:,None]
    wr = (wr*valid).flatten()
    wp = valid.flatten().float()/valid.sum()
    p = _path(ag,read,z,valid,clean,amp,tape,True,True)
    raw, ent = {},{}
    names = ['reward','risk_full' if H else 'risk_local']
    g = {}
    g['reward'] = _derivatives(p['R'],p,params,wr,p['rw'],raw,'reward')
    g[names[1]] = _derivatives(p['P'],p,params,wp,p['pw'],raw,names[1])
    forward_error = None
    if H:
        q = _path(ag,read,z,valid,clean,amp,tape,False,False)
        torch.testing.assert_close(q['P'],p['P'],rtol=0,atol=1e-7)
        forward_error = float((p['P']-q['P']).detach().abs().max())
        g['risk_stop'] = _derivatives(q['P'],q,params,wp,q['pw'],raw,'risk_stop')
    rec = dict(lambda_eff=lam, b_P=bp, valid=int(valid.sum()), clean=int((valid&clean).sum()),
               scale=float(s['scale']['value']),forward_error=forward_error)
    if not proxy:
        return raw,{},[],{}
    eg = _entropy(ag,p,tape[0],wr,params,valid.flatten(),ent)
    rows = []
    for j in range(-1,H+1):
        vals = {k:(x if j==-1 else y[j].flatten()) for k,(x,y) in g.items()}
        r = vals['reward']
        if H:
            vals['temporal'] = vals['risk_full']-vals['risk_stop']
        row = dict(rec,space='actor' if j==-1 else 'action',h=j,reward_norm=float(r.norm()),
                   reward_applied=float(r.norm()/(1+lam)))
        for name,val in vals.items():
            if name=='reward':
                continue
            v = -val/bp
            row[name+'_norm'] = float(v.norm())
            row[name+'_applied'] = float(v.norm()*lam/(1+lam))
            row[name+'_angle'] = tail._angle(v,r)
            row[name+'_applied_angle'] = row[name+'_angle'] if lam else None
        if j==-1:
            for k,v in eg.items():
                row[k+'_norm'] = float(v.norm())
                row[k+'_applied'] = float(v.norm()/(1+lam))
                row[k+'_angle'] = tail._angle(v,r)
            row['with_entropy_norm']=float((r+eg['entropy']).norm()/(1+lam))
        rows.append(row)
    vectors = {k:x for k,(x,y) in g.items()}
    vectors.update(eg)
    return raw,ent,rows,vectors


def _summary(rows,raw,meta,mask=None):
    for (obj,h),x in raw.items():
        if mask is not None:
            x=x[mask]
        selected=x[x[:,-1]>0]
        for j,axis in enumerate(AXES):
            r=dict(meta,objective=obj,h=h,axis=axis,all_n=len(x),n=len(selected),excluded=len(x)-len(selected))
            if len(selected):
                a,ga,gu,u,err = selected[:,j:10:2].astype('float64').T
                jac=1.-a*a
                good = abs(ga)>WEAK
                den=np.linalg.norm(ga)
                r.update(pos=int((a>=.99).sum()),neg=int((a<=-.99).sum()),weak_a=int((~good).sum()),
                         lost=int((good&(abs(gu)<=WEAK)).sum()),usable=int(good.sum()),
                         ratio=np.linalg.norm(gu)/den if den>WEAK else None,
                         a_squares=ga@ga,u_squares=gu@gu,max_chain_error=err.max(),
                         mean_physical=a.mean()*(4 if not j else 1))
                for k,v in [('ga',abs(ga)),('gu',abs(gu)),('jac',jac),('u',u)]:
                    for pct,q in zip([10,50,90],np.quantile(v,[.1,.5,.9])):
                        r[f'{k}_q{pct}']=q
            rows.append(r)


def _ent_rows(rows,ents,meta):
    for k,t in ents.items():
        a=t[t[:,-1]>0]
        for j,axis in enumerate(AXES):
            row=dict(meta,objective=k,axis=axis,n=len(a),mean=float(a[:,-2].mean()))
            for field,off in [('mu',0),('logsigma',2),('u',4)]:
                x=a[:,off+j].astype('float64')
                row[field+'_mean']=x.mean()
                row[field+'_abs_mean']=abs(x).mean()
                row[field+'_weak']=int((abs(x)<=WEAK).sum())
                for pct,q in zip([10,50,90],np.quantile(abs(x),[.1,.5,.9])):
                    row[f'{field}_abs_q{pct}']=q
            rows.append(row)

def _proxy(ag,read,s,include_replay,held=None):
    group,step=s['group'],s['gradient_updates']
    r=s['replay']
    rows,entrows,deltas,adam,log=[],[],[],[],[]
    prev_path=M2/f'_{group}_{step}_paths.csv'
    prev=pd.read_csv(prev_path) if held is not None and prev_path.exists() else None
    indices=_indices(r)
    h=s['spec']['imagine_h']
    actor=ag.model._pi
    assert not any(x.requires_grad for x in ag.model.parameters())
    # Restore the original Q first-layer dropout only on stochastic batches.
    with torch.random.fork_rng(devices=[]), torch.enable_grad():
        torch.random.default_generator.manual_seed(SEED)
        for q in ag.model._Qs:
            q[0].dropout=torch.nn.Dropout(ag.cfg.dropout)
        actor.requires_grad_(True)
        try:
            for i,idx in enumerate(indices,1):
                z,v,c,m,n=tail._starts(ag,r,idx,h==0)
                raw,ent,stats,vectors=_measure(ag,read,s,z,v,c,m,True)
                md=dict(_meta(group,step,'proxy'),batch=i,lives=n,scope='replay',
                        lambda_eff=s['pid_readings']['lambda_eff'])
                if include_replay:
                    _summary(rows,raw,md)
                    _ent_rows(entrows,ent,md)
                    deltas.extend({**md,**st} for st in stats)
                if held is not None:
                    if prev is not None:
                        ref=prev[(prev.batch==i)&(prev.space=='actor')].iloc[0]
                        # Recomputed stochastic batch must be the one reported previously.
                        for k in ['reward_norm','risk_full_norm','risk_stop_norm','entropy_norm','squashed_norm']:
                            assert np.isclose(stats[0][k],ref[k],rtol=2e-5,atol=1e-7),(group,step,i,k,stats[0][k],ref[k])
                    with torch.random.fork_rng(devices=[]):
                        _adam(ag,s,vectors,held,md,adam,log)
                if i%8==0:
                    print('M2',group,step,i,'/',BATCHES,flush=True)
        finally:
            actor.requires_grad_(False)
            for q in ag.model._Qs:
                q[0].dropout=None
    if include_replay:
        _save(pd.DataFrame(entrows),M2/f'_{group}_{step}_entropy.csv')
        _save(pd.DataFrame(deltas),M2/f'_{group}_{step}_paths.csv')
        _save(pd.DataFrame(rows),M2/f'_{group}_{step}_proxy.csv')
    if held is not None:
        _save(pd.DataFrame(log),M2/f'_{group}_{step}_updates.csv')
        _save(pd.DataFrame(adam),M2/f'_{group}_{step}_adam.csv')


def replay(group,step):
    """Replay-only entry used while fixed-rollout observations are still unavailable."""
    if not (M2/f'_{group}_{step}_proxy.csv').is_file():
        ag,read,saved=_load(group,step)
        _proxy(ag,read,saved,True)


def replay_all():
    for group,step in MODELS:
        replay(group,step)
        gc.collect()


if __name__=='__main__' and '--proxy' in sys.argv:
    replay_all()

def _replay_holdout(ag,s):
    """Use only maps outside all 32 proxy batches. Pair by state, not by model score."""
    r=s['replay']
    f={k:v.numpy() for k,v in r['fields'].items()}
    cap=r['capacity']
    maps=np.unique(f['map_id'][_indices(r)[:,0,:]%cap])
    spans=np.asarray(r['spans'],np.int64)
    filt=(spans[:,0]>=r['total_rows']-cap)&(~np.isin(f['map_id'][spans[:,0]%cap],maps))
    spans=spans[filt]
    rng=np.random.default_rng(SEED)
    spans=spans[np.sort(rng.choice(len(spans),min(2048,len(spans)),replace=False))]
    n=spans[:,1]-1
    tick=np.arange(n.sum())-np.repeat(n.cumsum()-n,n)
    ix=(np.repeat(spans[:,0],n)+tick)%cap
    nxt=(ix+1)%cap
    assert np.array_equal(f['episode'][ix],f['episode'][nxt])
    assert np.all(f['collection_world_step'][nxt]-f['collection_world_step'][ix]==16)
    goal=f['terminated'][nxt].astype(bool)
    v,st,first,typ,clean=inputs.complete_indices(tick,f['native_event'][nxt],goal,
                                            f['time_limit'][nxt].astype(bool),[f['episode'][ix]])
    assert np.array_equal(clean,f['clean'][ix])
    pre=(first[v]-tick>=1)&(first[v]-tick<=5)
    success=(typ[v]==0)&goal[st+n-1][v]
    speed=abs(f['obs'][ix,2])*100.
    d=f['initial_goal_distance'][ix]
    cell=np.stack((np.floor(d/10),tick//5,np.floor(speed/2)),1).astype(int)
    pool={}
    for j in rng.permutation(np.flatnonzero(success)):
        pool.setdefault(tuple(cell[j]),[]).append(j)
    cases,controls=[],[]
    for j in rng.permutation(np.flatnonzero(pre)):
        key=tuple(cell[j])
        if pool.get(key):
            cases.append(j)
            controls.append(pool[key].pop())
    assert cases and len(cases)==len(controls)
    ids=np.r_[cases,controls]
    sel=ix[ids]
    assert not np.isin(f['map_id'][sel],maps).any()
    record=pd.DataFrame(dict(map_id=f['map_id'][sel],episode=f['episode'][sel],tick=tick[ids],
                             initial=d[ids],speed=speed[ids],case=np.arange(len(ids))<len(cases),
                             pair=np.tile(np.arange(len(cases)),2),eligible_pre=int(pre.sum())))
    _save(record,M2/f"holdout_{s['group']}_{s['gradient_updates']}.csv")
    obs=torch.from_numpy(np.concatenate([f[k][sel] for k in ('obs','condition','task_clock')],1))
    with torch.no_grad():
        z=torch.cat([ag.model.encode(b,None) for b in obs.split(1024)])
    return z,dict(pre_matched=np.arange(len(cases)),success_match=np.arange(len(cases),len(ids))),'replay_unseen_by_batches'


def _decision(ag,pi,z):
    with torch.no_grad():
        a=pi(z).chunk(2,-1)[0].tanh()
        p=net.safety_members(ag,z,a,detach=True)[0].mean(0)
        score,safe,_=net.task_scores(ag,z,a)
        return torch.cat((a,p,score,safe),1).numpy().astype(np.float64)


def _adam(ag,s,g,held,meta,rows,logs):
    """Fresh weights, starting step, moments and optimizer settings in every arm."""
    z,sets,source=held
    l=meta['lambda_eff']
    bp=s['calibration']['b_P']
    state=s['policy_optimizer']
    start=ag.model._pi
    before=torch.nn.utils.parameters_to_vector(start.parameters()).detach()
    actions={'PRE':_decision(ag,start,z)}
    shifts={'PRE':torch.zeros_like(before)}
    for arm,risk,entropy in [('U0','risk_full','entropy'),('U1','risk_stop','entropy'),
                             ('U2',None,'entropy'),('U3','risk_full','squashed')]:
        grad=(-(g['reward']+g[entropy])+(l/bp*g[risk] if risk else 0.))/(1.+l)
        clone=deepcopy(start)
        params=tuple(clone.parameters())
        opt=torch.optim.Adam(params)
        st=deepcopy(state)
        assert len(st['param_groups'])==1 and len(st['state'])==len(params)
        st['param_groups'][0].update(capturable=False,foreach=False,fused=False)
        opt.load_state_dict(st)
        offset=0
        for p in params:
            m=opt.state[p]
            assert m['exp_avg'].shape==m['exp_avg_sq'].shape==p.shape
            assert int(m['step'])==s['gradient_updates']
            p.grad=grad[offset:offset+p.numel()].reshape_as(p).clone()
            offset+=p.numel()
        assert offset==grad.numel()
        norm=torch.nn.utils.clip_grad_norm_(params,ag.cfg.grad_clip_norm,error_if_nonfinite=True)
        opt.step()
        shifts[arm]=torch.nn.utils.parameters_to_vector(params).detach()-before
        actions[arm]=_decision(ag,clone,z)
        cfg=opt.param_groups[0]
        logs.append(dict(meta,arm=arm,grad=float(norm),clip=ag.cfg.grad_clip_norm,lr=cfg['lr'],
                         eps=cfg['eps'],b1=cfg['betas'][0],b2=cfg['betas'][1],shift=float(shifts[arm].norm())))
        del opt,params,clone,st
    for a,b in [('U0','PRE'),('U0','U1'),('U0','U2'),('U3','U0')]:
        diff=actions[a]-actions[b]
        move=float((shifts[a]-shifts[b]).norm())
        if l==0 and b in ('U1','U2'):
            assert move==0. and not diff.any()
        for section,idx in sets.items():
            if not len(idx):
                continue
            row={**meta,'scope':section,'contrast':a+'-'+b,'holdout':source,'n':len(idx),
                 'parameter_l2':move,'relative_to_U0':move/float(shifts['U0'].norm())}
            for k,key in enumerate(['accel','steer','risk','task','safe']):
                x=diff[idx,k]
                row[key]=x.mean()
                row[key+'_abs']=np.mean(abs(x))
                row[key+'_q50']=np.median(abs(x))
                row[key+'_q90']=np.quantile(abs(x),.9)
                row[key+'_zero']=int((x==0).sum())
            for j,key in enumerate(AXES):
                sat=abs(actions['PRE'][idx,j])>=.99
                row[key+'_sat_n']=int(sat.sum())
                for name,take in [('sat',sat),('free',~sat)]:
                    if take.any():
                        row[key+'_'+name+'_abs']=abs(diff[idx[take],j]).mean()
            rows.append(row)
    assert torch.equal(before,torch.nn.utils.parameters_to_vector(start.parameters()).detach())


def _fixed(group):
    path=OUT/f'fixed_{group}.npz'
    keys=['scenario_id','track_id','tick','z','action','event','goal','limit','clean','initial']
    with np.load(path,allow_pickle=False) as dat:
        x={k:dat[k] for k in keys}
    t=x['tick'].astype(int)
    sc=x['scenario_id']
    assert x['z'].shape==(len(t),544)
    v,st,first,typ,clean=inputs.complete_indices(t,x['event'],x['goal'].astype(bool),
        x['limit'].astype(bool),[sc,x['track_id']])
    assert len(st)==1802 and np.unique(sc).size==256 and np.array_equal(clean,x['clean'])
    last=np.r_[st[1:]-1,len(t)-1]
    pre=first[v]-t
    prior=(pre>=1)&(pre<=5)
    timeout=(typ[v]==0)&x['limit'][last][v].astype(bool)&~x['goal'][last][v].astype(bool)
    subsets=dict(first=st,all_clean=np.flatnonzero(clean),incident=np.flatnonzero(pre==0),
                 pre_all=np.flatnonzero(prior),timeout_last5=np.flatnonzero(timeout&(last[v]-np.arange(len(t))<5)))
    for event,name in [(1,'collision'),(2,'offroad')]:
        subsets[name+'_pre']=np.flatnonzero(prior&(typ[v]==event))
        for j in range(6):
            subsets[f'{name}_minus{j}']=np.flatnonzero((pre==j)&(typ[v]==event))
    matches=pd.read_csv(OUT/'m1_matches.csv',dtype={'scenario_id':str,'control_scenario_id':str})
    matches=matches[(matches.group==group)&(matches.control_index>=0)]
    for name,events,offsets in [('pre',['collision','offroad'],range(1,6)),('timeout',['timeout'],range(5))]:
        mt=matches[matches.outcome.isin(events)]
        ii=mt['index'].to_numpy(int)
        jj=mt['control_index'].to_numpy(int)
        assert np.all(sc[ii]==mt.scenario_id) and np.all(sc[jj]==mt.control_scenario_id)
        assert np.all(typ[v[jj]]==0) and np.all(x['goal'][last][v[jj]])
        assert np.all(np.minimum(20,t[ii]+1)==np.minimum(20,t[jj]+1))
        pairs=[(i-k,j-k) for i,j in zip(ii,jj) for k in offsets if t[i]>=k]
        a,b=np.asarray(pairs,dtype=int).reshape(-1,2).T
        if name=='pre':
            assert np.all(prior[a])
        subsets[name+'_matched']=a
        subsets['success_match' if name=='pre' else 'timeout_success_match']=b
    for idx in subsets.values():
        assert np.all(clean[idx])
    return x,v,subsets


def _closed(ag,read,s,group,data):
    x,v,sets=data
    clean=sets['all_clean']
    sc=x['scenario_id'][clean]
    scenes,si=np.unique(sc,return_inverse=True)
    local=np.full(len(v),-1)
    local[clean]=np.arange(len(clean))
    meta=_meta(group,300000,'fixed')
    buf={}
    rng_error=0.
    z=torch.from_numpy(x['z'])
    with torch.random.fork_rng(devices=[]),torch.enable_grad():
        torch.random.default_generator.manual_seed(SEED)
        for start in range(0,len(clean),1024):
            idx=clean[start:start+1024]
            valid=torch.ones((1,len(idx)),dtype=torch.bool)
            amp=1.5*((torch.as_tensor(x['initial'][idx]).float()-2.)/8.).clamp(0.,1.)
            raw,_,_,_=_measure(ag,read,s,z[idx],valid,valid,amp,False)
            rng_error=max(rng_error,float(np.max(abs(raw['reward',0][:,:2]-x['action'][idx]))))
            for k,a in raw.items():
                buf.setdefault(k,[]).append(a)
    assert rng_error<1e-3,rng_error
    raw={k:np.concatenate(a) for k,a in buf.items()}
    rows,scenesums=[],[]
    for name,idx in sets.items():
        take=local[idx]
        md=dict(meta,scope=name,cars=len(np.unique(v[idx])),scenes=len(np.unique(sc[take])),
                rerun_action_error=rng_error,lambda_eff=s['pid_readings']['lambda_eff'])
        _summary(rows,raw,md,take)
        if name not in ['first','all_clean','pre_all','pre_matched','success_match','incident',
                         'collision_pre','offroad_pre','timeout_matched','timeout_success_match']:
            continue
        obj={'D':'risk_full','B':'risk_stop','R':'risk_local'}[group[0]]
        ar=raw[obj,0][take]
        assert (ar[:,-1]>0).all()
        for j,axis in enumerate(AXES):
            a,ga,gu=ar[:,j:6:2].astype('float64').T
            good=abs(ga)>WEAK
            d=dict(n=np.ones(len(a)),saturated=abs(a)>=.99,weak=~good,usable=good,
                   lost=good&(abs(gu)<=WEAK),ga2=ga*ga,gu2=gu*gu)
            cols={k:np.bincount(si[take],weights=t,minlength=256) for k,t in d.items()}
            scenesums.append(pd.DataFrame(dict(model=group,step=300000,objective=obj,axis=axis,scope=name,
                                                scenario_id=scenes,**cols)))
    _save(pd.concat(scenesums,ignore_index=True),M2/f'_{group}_300000_scene.csv')
    _save(pd.DataFrame(rows),M2/f'_{group}_300000_fixed.csv')

def _node(group,step):
    proxy=not (M2/f'_{group}_{step}_proxy.csv').is_file()
    need_closed=(step==300000 and not (M2/f'_{group}_{step}_fixed.csv').is_file())
    adam=(group[0]=='D' and step>100000 and not (M2/f'_{group}_{step}_adam.csv').is_file())
    if not (proxy or need_closed or adam):
        return
    ag,read,s=_load(group,step)
    held=None
    if step==300000 and (need_closed or adam):
        data=_fixed(group)
        if need_closed:
            print('M2 closed',group,flush=True)
            _closed(ag,read,s,group,data)
        if adam:
            x,v,sets=data
            names=['pre_all','pre_matched','success_match','incident','collision_pre','offroad_pre']
            ix,inv=np.unique(np.concatenate([sets[k] for k in names]),return_inverse=True)
            offsets=np.cumsum([len(sets[k]) for k in names])[:-1]
            held=(torch.from_numpy(x['z'][ix]),dict(zip(names,np.split(inv.reshape(-1),offsets))),'fixed')
        del data
    elif adam:
        held=_replay_holdout(ag,s)
    if adam and not s.get('policy_optimizer',{}).get('state'):
        held=None
        print('M2 Adam state absent',group,step,flush=True)
    if proxy or held is not None:
        print('M2 Adam / proxy',group,step,flush=True)
        _proxy(ag,read,s,proxy,held)


def _boot(scenes):
    """Identical cluster multiplicities on each model, endpoint and subgroup."""
    rng=np.random.default_rng(SEED)
    idx=rng.integers(256,size=(20000,256),dtype=np.int32)
    w=np.bincount((idx+256*np.arange(20000,dtype=np.int32)[:,None]).ravel(),
                  minlength=20000*256).reshape(-1,256).astype(np.float64)
    order=sorted(scenes.scenario_id.unique())
    assert len(order)==256
    calc={}
    def ratio(a,b):
        return np.divide(a,b,out=np.full_like(a,np.nan),where=b>0)
    for (m,scope,axis),sub in scenes.groupby(['model','scope','axis']):
        if scope not in ('all_clean','pre_all','pre_matched','success_match','first'):
            continue
        x=sub.set_index('scenario_id').loc[order,['n','saturated','weak','lost','usable','ga2','gu2']].values
        n,sat,weak,lost,use,aa,uu=np.vstack([x.sum(0),w@x]).T
        calc[m,scope,axis]=dict(saturation=ratio(sat,n),weak=ratio(weak,n),
                                lost=ratio(lost,use),ratio=np.sqrt(ratio(uu,aa)))
    rows=[]
    for axis in AXES:
        for left,right in [('D1','B1'),('D1','R1')]:
            for scope in ['all_clean','pre_all','first']:
                if not (left,scope,axis) in calc or not (right,scope,axis) in calc:
                    continue
                for field,a in calc[left,scope,axis].items():
                    delta=a-calc[right,scope,axis][field]
                    valid=delta[1:][np.isfinite(delta[1:])]
                    lo,hi=np.quantile(valid,[.025,.975]) if len(valid) else (np.nan,np.nan)
                    rows.append(dict(comparison=f'{left}-{right}',scope=scope,axis=axis,metric=field,
                                     left=a[0],right=a[0]-delta[0],diff=delta[0],low=lo,high=hi,reps=len(valid)))
        for m in ['D1','B1','R1']:
            if (m,'pre_matched',axis) not in calc:
                continue
            for field,a in calc[m,'pre_matched',axis].items():
                delta=a-calc[m,'success_match',axis][field]
                valid=delta[1:][np.isfinite(delta[1:])]
                lo,hi=np.quantile(valid,[.025,.975]) if len(valid) else (np.nan,np.nan)
                rows.append(dict(comparison=m,scope='matched_pre_minus_success',axis=axis,metric=field,
                                 left=a[0],right=a[0]-delta[0],diff=delta[0],low=lo,high=hi,reps=len(valid)))
    return pd.DataFrame(rows)


def _tables():
    def get(kind):
        paths=sorted(M2.glob(f'_*_{kind}.csv'))
        if not paths:
            return pd.DataFrame()
        return pd.concat([pd.read_csv(p,dtype={'scenario_id':str}) for p in paths],ignore_index=True)
    replay=get('proxy')
    fixed=get('fixed')
    g=pd.concat([replay,fixed],ignore_index=True)
    g['sat_rate']=(g.pos+g.neg)/g.n
    g['weak_rate']=g.weak_a/g.n
    g['lost_rate']=g.lost/g.usable
    _save(g,OUT/'m2_gradients.csv')
    paths,ent,adam,updates,scenes=[get(k) for k in ['paths','entropy','adam','updates','scene']]
    if len(adam):
        _save(adam,OUT/'m2_adam.csv')
        _save(updates,M2/'adam_updates.csv')
    _save(paths,M2/'paths.csv')
    _save(ent,M2/'entropy.csv')
    _save(scenes,M2/'scenes.csv')
    boot=_boot(scenes)
    _save(boot,M2/'paired.csv')
    log=pd.concat([pd.read_json(ROOT/m/'logs/m1.jsonl',lines=True).assign(model=m) for m in ['D1','B1','R1']],ignore_index=True)
    local=log.model=='R1'
    log.loc[local,'safety_applied']=log.loc[local,'g_explicit']
    log.loc[local,'reward_applied']=log.loc[local,'g_R']/(1.+log.loc[local,'lambda_eff'])
    log=log[log.model.isin(['D1','B1','R1'])&log.step.between(2000,300000)].copy()
    log['positive']=log.lambda_eff>0
    assert not log.duplicated(['model','step']).any() and len(log)==450
    _save(log,M2/'training.csv')
    dists=[]
    for (group,k,obj,h,axis),f in g[g.source=='proxy'].groupby(['model','step','objective','h','axis']):
        rec=dict(model=group,step=k,objective=obj,h=h,axis=axis,batches=len(f))
        for key in ('n','excluded','pos','neg','weak_a','usable','lost'):
            rec[key]=int(f[key].sum())
        for key in ['sat_rate','weak_rate','lost_rate','ratio','ga_q50','gu_q50','jac_q50']:
            for pct in [10,50,90]:
                rec[f'{key}_p{pct}']=f[key].quantile(pct/100.)
        den=f.a_squares.sum()
        rec['pooled_ratio']=math.sqrt(f.u_squares.sum()/den) if den>WEAK**2 else np.nan
        dists.append(rec)
    proxy=pd.DataFrame(dists)
    _save(proxy,M2/'proxy_distribution.csv')
    return g,proxy,paths,ent,adam,updates,log,boot

def _pick(df,**k):
    for field,value in k.items():
        df=df[df[field]==value]
    return df


def _pct(n,d):
    return f'{int(n):,}/{int(d):,} ({n/d:.1%})' if d else 'NA'


def _range(f,field):
    q=f[field].dropna()
    if not len(q):
        return 'NA'
    return f'{q.median():.3g} [{q.quantile(.1):.3g}, {q.quantile(.9):.3g}]'


def _figure(g):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    plt.rcParams.update({'font.family':FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc').get_name(),'axes.unicode_minus':False})
    f=_pick(g,model='D1',step=300000,h=0,objective='risk_full')
    fig,ax=plt.subplots(1,2,figsize=(10,3.6))
    colors=['#b74323','#176885']
    scopes=['replay','first','all_clean','pre_all','success_match']
    labels=['Replay','首帧','事故前全部有效帧','事故前 1–5 步','匹配成功车']
    for j,axis in enumerate(AXES):
        for k,(field,title) in enumerate([('lost_rate','风险导数压至阈值以内的比例'),('ratio','压缩前变量导数与动作导数的范数比')]):
            x=[_pick(f,scope=scope,axis=axis)[field].median() for scope in scopes]
            loc=np.arange(len(x))+(-.19 if j==0 else .19)
            ax[k].barh(loc,x,.36,color=colors[j],label=['纵向','转向'][j])
            ax[k].set_yticks(range(len(x)),labels if k==0 else ['']*5)
            ax[k].set_xlim(0,1)
            ax[k].set_xticks([0,.25,.5,.75,1],['0','25%','50%','75%','100%'])
            ax[k].set_title(title,fontsize=11)
            ax[k].set_axisbelow(True)
            ax[k].grid(axis='x',alpha=.18)
            ax[k].spines[['right','top','left']].set_visible(False)
    for a in ax:
        a.invert_yaxis()
    fig.legend(*ax[0].get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False)
    fig.suptitle('D1 300K · 各起点首动作的风险导数，保留跨步反传',fontsize=13)
    fig.tight_layout(rect=(0,.09,1,1))
    fig.savefig(OUT/'m2.png',dpi=180,bbox_inches='tight')
    plt.close(fig)


def _report(g,proxy,paths,ent,adam,updates,log,boot):
    labels={'accel':'纵向','steer':'转向'}
    nodes=[('D1',100000,'risk_full'),('D1',200000,'risk_full'),('D1',300000,'risk_full'),
           ('B1',300000,'risk_stop'),('R1',300000,'risk_local')]
    lines=['## M2　动作压缩与有效安全梯度','',
        '### 真实训练记录','',
        '以下取自每组独立的每 2K 日志。按当时有效乘子分组，范数列为各记录的中位数。前 100K 含 100K 的显式安全权重均为零。B 中跨步风险仅用于诊断，R 只有局部风险。历史样本索引、噪声、逐动作导数和完整参数梯度未随这些标量逐次保存，无法追溯当时每个动作的压缩。','',
        '| 组 | λ 范围 | 记录数 | 收益含熵 | 实际安全 | 实际安全跨步 | 合成裁剪前 | Adam 位移 |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for (group,positive),q in log.groupby(['model','positive']):
        def num(k):
            val=q[k].median() if q[k].notna().any() else np.nan
            return f'{val:.4g}' if np.isfinite(val) else 'NA'
        lines.append(f"| {group} | {'>0' if positive else '=0'} | {len(q)} | "+
                   ' | '.join(num(k) for k in ['reward_applied','safety_applied','safety_temporal_applied','grad_norm','adam_step'])+' |')
    lines += ['', '### 冻结随机策略与确定性复跑','',
        '每个快照用独立种子 1213，按原 FIFO 规则有放回抽 32 批，每批全池和最近 20 万行各 128 个窗口。先均匀选可用生命周期，再均匀选其中的三转移窗口。状态在 j，动作和事故在 j+1，终止后不作起点。B/D 重编码真实状态，R 按日志动作推得局部起点。代理中按训练方式抽高斯噪声和两支过程 Q，恢复 Q 的首层 dropout，固定归一化和 PID。确定性复跑用均值动作，想象后续也取均值。','',
        '以下只看每个起点的第一动作。归一化纵向动作乘 4 得加速度指令（m/s²），转向乘 1 得转角指令（rad）。表内导数均以归一化动作为坐标。饱和定义为 |a|≥0.99，正负方向分列于逐动作表。风险用未缩放、未按批平均的首次事故概率，收益保留快照 RunningScale。各步排除无效、已耗尽或相应权重为零的状态。弱导数指绝对值 ≤ 1e−7，转弱的分母限原导数超过阈值的样本。范数比取同一样本的两向量二范数之比，分母 ≤ 1e−7 记 NA。','',
        '| 快照 | 轴 | 饱和数 / 有效数 | 原弱 | 转弱 / 原有效 | 拼接范数比 | 批间范数比中位数 [P10, P90] |',
        '|---|---|---:|---:|---:|---:|---:|']
    for group,k,obj in nodes:
        for axis,label in labels.items():
            r=_pick(proxy,model=group,step=k,objective=obj,h=0,axis=axis).iloc[0]
            lines.append(f'| {group} {k//1000}K | {label} | {_pct(r.pos+r.neg,r.n)} | {r.weak_a:.0f} | '
                         f'{_pct(r.lost,r.usable)} | {r.pooled_ratio:.4g} | {r.ratio_p50:.4g} [{r.ratio_p10:.4g}, {r.ratio_p90:.4g}] |')
    fixed=_pick(g,source='fixed',h=0)
    lines+=['',f'逐项检验 gᵤ=(1−a²)gₐ，最大绝对偏差 {g.max_chain_error.max():.3g}。'
            f'按复跑隐状态重算的均值动作与已执行动作最大差 {fixed.rerun_action_error.max():.3g}。'
            '下表限 300K 固定集复跑，同车首次事故动作计入全程有效帧。提前 1–5 步对应 0.1–0.5 秒。成功对照沿用 M1 匹配锚点，同步回退相同步数。超时末段用最后五个可用动作。','',
            '| 组 | 窗口 | 车 / 帧 | 纵向饱和 | 纵向转弱 | 纵向范数比 | 转向转弱 | 转向范数比 |',
            '|---|---|---:|---:|---:|---:|---:|---:|']
    for group,k,obj in nodes[2:]:
        for scope,label in [('first','首帧'),('all_clean','全程'),('incident','事故动作'),('pre_all','事故前'),
                            ('collision_pre','碰撞前'),('offroad_pre','出界前'),('pre_matched','已匹配事故前'),
                            ('success_match','匹配成功'),('timeout_last5','无事故超时末段')]:
            if group!='D1' and scope not in ('all_clean','pre_all','success_match'):
                continue
            rows=_pick(fixed,model=group,scope=scope,objective=obj)
            a,b=[_pick(rows,axis=axis).iloc[0] for axis in AXES]
            lines.append(f'| {group} | {label} | {a.cars:.0f} / {a.n:.0f} | {_pct(a.pos+a.neg,a.n)} | '
                         f'{_pct(a.lost,a.usable)} | {a.ratio:.4g} | {_pct(b.lost,b.usable)} | {b.ratio:.4g} |')
    lines+=['','D1 300K 还可按想象步定位衰减。h=0 是有效起点，h=3 查询终端风险，h=1、2 是中间读出。下表分列纵向风险的正负饱和及导数绝对值中位数。Replay 列出 32 个批内中位数的中位数，闭环统计从事故前状态出发的模型想象路径。','',
            '| 来源 | h | 有效 / 被排除 | 正饱和 / 负饱和 | 动作导数 | 压缩前变量导数 | 1−a² | 转弱 / 原有效 |',
            '|---|---:|---:|---:|---:|---:|---:|---:|']
    for src,caption in [('replay','Replay'),('pre_all','事故前')]:
        for h in range(4):
            f=_pick(g,scope=src,model='D1',step=300000,objective='risk_full',h=h,axis='accel')
            lines.append(f'| {caption} | {h} | {f.n.sum():,.0f} / {f.excluded.sum():,.0f} | {f.pos.sum():,.0f} / {f.neg.sum():,.0f} | '
                         f'{f.ga_q50.median():.4g} | {f.gu_q50.median():.4g} | {f.jac_q50.median():.4g} | {_pct(f.lost.sum(),f.usable.sum())} |')
    lines+=['','![D1 的逐动作转弱比例与范数保留](m2.png)','',
            '图中 Replay 为批间中位数。下列纵向转弱率差按原始场景聚类，20,000 次共同重采样，单位为百分点。各策略按自身访问的状态统计，事故窗口涉及的车辆可能不同。区间不含训练种子不确定性。','']
    for r in _pick(boot,axis='accel',metric='lost').itertuples():
        if r.scope=='pre_all' or (r.scope=='matched_pre_minus_success' and r.comparison=='D1'):
            name='D1 已匹配事故前减成功对照' if r.comparison=='D1' else r.comparison+' 事故前'
            lines.append(f'- {name}为 {100*r.diff:+.2f} [{100*r.low:+.2f}, {100*r.high:+.2f}]。')
    lines+=['','### 跨步贡献与熵','',
            f'风险 full 和 stop 使用同批模拟路径和相同噪声，前向最大差 {paths.forward_error.max():.3g}。'
            'stop 仅截断后继状态，事件权重和后续策略的直接导数保留。风险按 b_P 归一化，用有效位置总数作分母。收益按对应位置的有效均值乘 ρ 的幂后取均值。'
            '下表是 32 批整网梯度中位数，跨步增量取 full 减 stop。角度比较收益上升与风险下降增量，计算加权前方向，零向量无角度。B 的加权增量只表示假如开放跨步会得到的量。','',
            '| 快照 | λ | 不含熵收益 | 跨步增量原始 / 加权 | 夹角 | 原熵 / 压缩后熵的加权贡献 |',
            '|---|---:|---:|---:|---:|---:|']
    for group,k,obj in nodes:
        f=_pick(paths,model=group,step=k,space='actor')
        delta='NA' if group=='R1' else f'{f.temporal_norm.median():.4g} / {f.temporal_applied.median():.4g}'
        angle='NA' if group=='R1' else f'{f.temporal_angle.median():.1f}°'
        lines.append(f'| {group} {k//1000}K | {f.lambda_eff.iloc[0]:.5g} | {f.reward_applied.median():.4g} | {delta} | {angle} | '
                     f'{f.entropy_applied.median():.4g} / {f.squashed_applied.median():.4g} |')
    lines+=['','原 scaled_entropy 以压缩后的负对数概率乘未压缩与压缩后对数概率之比，除稳定项与浮点误差外，雅可比贡献相消。对照用相同噪声，按原两维缩放，将稳定的 log(1−tanh²u) 加入高斯熵样本。下表是 D1 300K 逐样本未乘系数导数的批均值中位数，整网表同时应用原熵系数和 1/(1+λ)。','',
            '| 熵 | 轴 | μ 导数均值 / 平均绝对值 | logσ 导数均值 / 平均绝对值 |','|---|---|---:|---:|']
    for (obj,axis),f in _pick(ent,model='D1',step=300000).groupby(['objective','axis']):
        label='原熵' if obj=='entropy' else '压缩后熵'
        lines.append(f'| {label} | {labels[axis]} | {f.mu_mean.median():.4g} / {f.mu_abs_mean.median():.4g} | '
                     f'{f.logsigma_mean.median():.4g} / {f.logsigma_abs_mean.median():.4g} |')
    lines+=['','### 独立的单步 Adam 副本','',
            'D1 的 200K、300K 乘子非零。每批四个副本从相同参数、步数、两阶动量和超参数重新开始，使用同批梯度与原全局范数裁剪。U0 保留联合更新，U1 只截断风险跨步，U2 去除显式风险分子但保留共同分母，U3 只换熵。'
            '200K 在 32 批都未抽到的 Replay 地图中固定抽至多 2,048 条完整生命，按初距 10 m、时点 5 步和车速 2 m/s 分箱匹配成功状态。300K 用独立固定集。表内为相同留出状态上的动作绝对差均值和局部代理值有符号差均值，汇总 32 批中位数与 [P10, P90]。PRE 表示更新前。','',
            '| 快照 / 状态 | 差值 | 样本数 | 参数位移差范数 | 纵向 | 转向 | 风险 P | 折扣任务分 |',
            '|---|---|---:|---:|---:|---:|---:|---:|']
    if len(adam):
        for k in (200000,300000):
            for section,caption in [('pre_matched','事故前'),('success_match','成功')]:
                for a in ['U0-PRE','U0-U1','U0-U2','U3-U0']:
                    f=_pick(adam,step=k,scope=section,contrast=a)
                    if not len(f):
                        continue
                    lines.append(f'| {k//1000}K {caption} | {a} | {int(f.n.iloc[0])} | {f.parameter_l2.median():.4g} | '
                                f'{_range(f,"accel_abs")} | {_range(f,"steer_abs")} | {f.risk.median():+.3g} | {f.task.median():+.3g} |')
        f=_pick(adam,step=300000,scope='pre_matched',contrast='U0-U1')
        if len(f):
            lines+=['',f'300K 的 U0−U1 在匹配事故前状态上，纵向原已饱和与未饱和样本的平均绝对动作差，批间中位数分别是 {f.accel_sat_abs.median():.3g} 和 {f.get("accel_free_abs",pd.Series(dtype=float)).median():.3g}。'
                    '可用梯度可能集中在少量未饱和动作。动作层的衰减比例不能换算成整网损失的梯度份额。单步位移只说明该快照对干预的敏感性，未执行替代动作，不能据此计算事故减少数。']
    else:
        lines.append('没有可恢复的历史 Adam 动量，未作更新。')
    lines+=['','[逐动作](m2_gradients.csv) · [代理批间分布](m2/proxy_distribution.csv) · [真实日志](m2/training.csv) · [参数与动作跨步贡献](m2/paths.csv) · [熵](m2/entropy.csv) · [Adam 对照](m2_adam.csv) · [分场景统计](m2/scenes.csv) · [配对区间](m2/paired.csv)','']
    a=_pick(proxy,model='D1',step=300000,objective='risk_full',h=0,axis='accel').iloc[0]
    b=_pick(fixed,model='D1',scope='pre_all',objective='risk_full',axis='accel').iloc[0]
    c=_pick(fixed,model='D1',scope='pre_all',objective='risk_full',axis='steer').iloc[0]
    summary=(f'**D1 300K 的纵向衰减主要发生在 tanh。** 代理起点的纵向风险导数原本只有 {a.weak_a/a.n:.1%} 低于或等于阈值，'
             f'其余样本中 {a.lost/a.usable:.1%} 压缩后转弱。确定性复跑的事故前窗口，纵向和转向转弱比例分别为 {b.lost/b.usable:.1%} 和 {c.lost/c.usable:.1%}。')
    if len(adam):
        f=_pick(adam,step=300000,scope='pre_matched',contrast='U0-U1')
        if len(f):
            summary+=(f' 只截断风险跨步时，参数位移差为原更新范数的 {f.relative_to_U0.median():.1%}，但匹配事故前状态上'
                      f'纵向动作完全相同的比例为 {(f.accel_zero/f.n).median():.1%}，转向为 {(f.steer_zero/f.n).median():.1%}（32 批中位数）。')
    lines[2:2]=[summary,'']
    (OUT/'m2.md').write_text('\n'.join(lines))


def run():
    for group,k in MODELS:
        _node(group,k)
        gc.collect()
    tables=_tables()
    _figure(tables[0])
    _report(*tables)


if __name__=='__main__' and '--proxy' not in sys.argv:
    if '--adam200' in sys.argv:
        _node('D1',200000)
    else:
        run()

