"""Pilot18 corrections. Operate only on the deterministic head of the shared EMA."""
from pathlib import Path
import numpy as np
import torch
from torch import nn
from pilot_09_policy_keep.core09 import get,save,load,dump,table,mu,pi,digest
import correct17 as old
from traj17 import windows,subset,native_check

def turn(r):
    return float(r['initial_distance'])<100 and abs(float(r['bearing_deg']))>=25

def frame_tags(d,groups):
    return torch.tensor([turn(groups[int(i)]) for i in d['mid']]).repeat_interleave(d['n'])

def balanced_raw(x,alpha):
    # Exactly x in the forward. Only the kinematic branch uses this Jacobian.
    return x.detach()+(x-x.detach())*alpha

def directions(loss,raw,params):
    v=torch.autograd.grad(loss,raw,retain_graph=True)[0]
    g=torch.stack([old.gradient((raw[:,j]*v[:,j]).sum(),params) for j in range(2)])
    return g,v

def scale(model,d,w,draw,cfg,method,folder,block):
    params=list(model.values())
    rows=[]
    speed_stats=[]
    for b in range(16):
        i=draw['demo'][b]
        raw=mu(d['z'][i],model)
        loss=old.bce(raw,d['a'][i]).mean()
        gb,_=directions(loss,raw,params)
        ids,batch=subset(w,i,len(d['a']))
        z=mu(d['z'][ids],model)
        lt=old.trajectory(z.tanh(),batch,cfg)*cfg['lambda_traj']
        gt,v=directions(lt,z,params)
        if b==0:
            for target,g in [(lt,gt),(loss,gb)]:
                torch.testing.assert_close(old.gradient(target,params),g.sum(0),rtol=2e-4,atol=2e-5)
        sp=d['motion'][ids,0,2].abs()
        for band,mask in [('slow',sp<2),('mid',(sp>=2)&(sp<10)),('fast',sp>=10)]:
            # Current teacher speed of the action receiving the gradient, including future terms.
            part=v*mask[:,None]
            stat=dict(block=block,batch=b,band=band,frames=int((part.abs().sum(1)>0).sum()))
            for j,name in enumerate(['u','s']):
                stat['l1_'+name]=float(part[:,j].abs().sum())
                stat['grad_'+name]=float(old.gradient((z[:,j]*part[:,j]).sum(),params).norm())
            speed_stats.append(stat)
        bu,bs=gb.norm(dim=1).tolist()
        tu,ts=gt.norm(dim=1).tolist()
        assert bu>0 and bs>0
        rows.append(dict(block=block,batch=b,bce_u=bu,bce_s=bs,traj_u=tu,traj_s=ts,
             r_u=tu/bu,r_s=ts/bs,cross=float(gt[0]@gt[1]),r_all=float(gt.sum(0).norm()/gb.sum(0).norm())))
    ru,rs=[float(np.median([r[k] for r in rows])) for k in ('r_u','r_s')]
    ax,ay=[.5/r if r>.5 else 1. for r in (ru,rs)]
    def sq(u,s):
        return sum((u*r['traj_u'])**2+(s*r['traj_s'])**2+2*u*s*r['cross'] for r in rows)
    # Single coefficient with the same RMS parameter-norm as axis balancing on these very batches.
    den=sq(1.,1.)
    unif=float(np.sqrt(sq(ax,ay)/den)) if den>0 else 1.
    if method=='G':assert unif<=1.00001
    alpha=torch.tensor({'B':[1.,1.],'E':[1.,1.],'F':[ax,ay],'G':[unif,unif]}[method])
    assert torch.equal(balanced_raw(z,alpha),z)
    torch.testing.assert_close(old.gradient(old.trajectory(balanced_raw(z,alpha).tanh(),batch,cfg)*cfg['lambda_traj'],params),
        alpha[0]*gt[0]+alpha[1]*gt[1],atol=3e-5,rtol=3e-4)
    table(folder/f'ratios{block}.csv',rows)
    table(folder/f'speeds{block}.csv',speed_stats)
    return alpha,dict(r_u=ru,r_s=rs,r_all=float(np.median([r['r_all'] for r in rows])),
                      uniform=unif,axis_u=ax,axis_s=ay,alpha_u=float(alpha[0]),alpha_s=float(alpha[1]),
                      rms_axis=np.sqrt(sq(ax,ay)/16).item(),rms_uniform=np.sqrt(sq(unif,unif)/16).item())

def update(ck,cache,parts,d,method,cfg,folder,b,groups,control=None,history_start=None):
    start=ck['step']
    assert start==b*256 and ck['parent_id']==cache['parent_id'] and ck['seed']==909
    old.checked_step(ck,cache['parent_id'],start)
    head={k:v.detach().clone().requires_grad_(True) for k,v in ck['head'].items()}
    opt=torch.optim.Adam(head.values(),lr=3.e-5)
    opt.load_state_dict(ck['optim'])
    p=old.pool(cache,parts)
    if method!='C':p['new']['n']=p['new']['n'][:0]
    plan=old.sample(p,len(d['a']) if history_start is None else history_start,start)
    if history_start is not None:
        for j,i in enumerate(plan['demo']):
            g=np.random.default_rng([909,start+j+1,18])
            i[32:]=torch.from_numpy(g.integers(history_start,len(d['a']),size=32))
    if method!='C':
        assert plan['ordinary'].size(1)==48 and plan['critical'].size(1)==16
    active=method not in ('A','C')
    w=windows(d)
    native_check(d,w)
    eligible=frame_tags(d,groups)
    if history_start is not None:
        # Normalize overlap/length within each half, since the two frame distributions have different sizes.
        split=int(torch.searchsorted(d['n'].cumsum(0),history_start))+1
        assert d['n'][:split].sum()==history_start
        n=len(d['n'])
        m=len(d['a'])
        w['weight']*=torch.where(w['ix']<history_start,history_start/split,(m-history_start)/(n-split))/(m/n)
    if method!='B':
        w['weight']*=eligible[w['ix']]
    info=dict(block=b,step=start+256,method=method,n_frames=len(d['a']),segments=len(d['n']),
              turn_frames=int(eligible.sum()),turn_draws=int(eligible[plan['demo']].sum()),
              hist_draws=0 if history_start is None else 32*256)
    if active:
        alpha,metrics=scale(head,d,w,plan,cfg,method,folder,b)
        info.update(metrics)
    print('begin',folder.name,info,flush=True)
    stats=[]
    for j,i in enumerate(plan['demo']):
        x,y,_,z,win=old.batch(d,p,plan,j,w if active else None)
        pred=mu(x,head)
        a,k=old.bce(pred,y).split(64)
        bce,keep=a.mean(),k.mean()
        lt=bce.new_zeros(())
        if active:
            q=balanced_raw(mu(z,head),alpha)
            lt=cfg['lambda_traj']*old.trajectory(q.tanh(),win,cfg)
        loss=(bce+lt+32*keep)/33
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm=nn.utils.clip_grad_norm_(list(head.values()),1.,error_if_nonfinite=True)
        if control is None:opt.step()
        else:control.step(head,opt,j)
        stats.append(dict(step=start+j+1,bce=bce.item(),keep=keep.item(),weighted_traj=lt.item(),
                          loss=loss.item(),grad=float(norm)))
    assert np.isfinite([list(r.values()) for r in stats]).all()
    for key in ['_pi.2.weight','_pi.2.bias']:assert torch.equal(head[key][2:],ck['head'][key][2:])
    new=dict(head={k:v.detach() for k,v in head.items()},optim=opt.state_dict(),step=start+256,
             parent_id=cache['parent_id'],seed=909,traj_config=cfg)
    old.checked_step(new,cache['parent_id'],start+256)
    table(folder/f'update{b}.csv',stats)
    dump(folder/f'method{b}.json',info)
    save(folder/f'draws{b}.pt',plan)
    save(folder/f'round{b}.pt',new)
    restored=get(folder/f'round{b}.pt')
    assert torch.equal(mu(x,head),mu(x,restored['head']))
    if control is not None:control.finish(folder,b)
    return restored
