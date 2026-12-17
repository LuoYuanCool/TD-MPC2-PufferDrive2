"""No logged suffix, episode label or simulated event enters the three-step graph."""
from shared import *
import torch.nn.functional as F

def starts():
    # inputs.common_sample also writes a table in the parent. Read its initial states only.
    cv9=EXP/'C_v9'
    src=json.loads((cv9/'D/evaluations/300000/default_actor.json').read_text())['first_life']
    with np.load(cv9/src,allow_pickle=False) as x:
        m=x['tick']==0
        sc=x['scenario_id'][m]
        keys=pd.MultiIndex.from_arrays([sc,x['track_id'][m]],names=['scenario_id','track_id'])
        obs=x['obs'][m]
        assert keys.is_unique and obs.shape==(1802,1126) and np.unique(sc).size==256
        assert np.all(obs[:,-5:-1]==1.)
        return dict(keys=keys,obs=obs,initial=x['start_goal_distance'][m],cluster=sc)

def path(ag,read,z,a,full,tape=None,mask=None):
    """J at each possible cut on one common path. w is never detached."""
    def p(z,a):
        return network.safety_members(ag,z,a,detach=True)[0].mean(0)
    w=ag.before_deadline(z).float()
    if mask is not None:
        w=w*mask.reshape(-1,1)
    total=torch.zeros_like(w)
    ps=[p(z,a)]
    scores=[w*ps[0]]
    parts=[]
    weights=[w]
    for j in range(3):
        _,joint=read(z,a)
        n,g,c,b=joint.split(1,-1)
        q=c+b
        zp=ag.model.next(z,a,None)
        if not full: zp=zp.detach()
        alive=ag.before_deadline(zp)
        z=torch.where(alive,zp,0.)
        if tape is None:
            a=network.actor(ag,z)
        else:
            mu,raw=ag.model._pi(z).chunk(2,dim=-1)
            sd=network.math.log_std(raw,ag.model.log_std_min,ag.model.log_std_dif).exp()
            a=(mu+sd*tape[j]).tanh()
        pp=p(z,a)
        s=n*alive
        parts.append(w*(q+s*pp-ps[-1]))
        total=total+w*q
        w=w*s
        weights.append(w)
        scores.append(total+w*pp)
        ps.append(pp)
    return torch.cat(scores,1),torch.cat(parts,1),torch.cat(weights,1)


def paired(v,scope,a,ga,gb,**extra):
    """Gradients of individual risks before reduction. Coordinates are measured separately."""
    a=a.detach().cpu().double().numpy()
    for name,g in [('H1',ga),('H3',gb)]:
        x=g.detach().cpu().double().numpy()
        for j,axis in enumerate(('long','steer')):
            d=a[:,j]
            r=x[:,j]
            s=(1-d*d)*r
            n=len(d)
            eps=1e-7
            pos=int((d>=.99).sum());neg=int((d<=-.99).sum())
            m=dict(row='saturation',scope=scope,horizon=name,axis=axis,n=n,
                   positive_n=pos,negative_n=neg,positive_rate=pos/n,negative_rate=neg/n,
                   saturated_n=pos+neg,saturated=(pos+neg)/n,eps=eps,**extra)
            for tag,q in [('raw',r),('pretanh',s)]:
                m[tag+'_norm']=np.linalg.norm(q)
                m[tag+'_rms']=np.sqrt(np.mean(q*q))
                m[tag+'_mean_abs']=np.abs(q).mean()
                m[tag+'_tiny_n']=int((abs(q)<=eps).sum())
                m[tag+'_tiny']=m[tag+'_tiny_n']/n
            m['retained']=m['pretanh_norm']/m['raw_norm'] if m['raw_norm'] else None
            v.append(m)


def action_probes(ag,read,full,obs,action=None):
    data=[]
    for k in range(0,len(obs),768):
        z=ag.model.encode(torch.as_tensor(obs[k:k+768]),None).detach()
        det=network.actor(ag,z).detach()
        a=det.clone() if action is None else torch.as_tensor(action[k:k+768]).detach()
        a.requires_grad_(True)
        J,parts,w=path(ag,read,z,a,full)
        g1=torch.autograd.grad(J[:,1].sum(),a,retain_graph=True)[0]
        g3=torch.autograd.grad(J[:,3].sum(),a)[0]
        p=read(z,a.detach())[1]
        data.append([v.detach() for v in (J,parts,w,det,g1,g3,p)])
    return [torch.cat(v) for v in zip(*data)]


def first_compare(ag,read,group,k,shared,wboot,gm):
    d=inputs.first_frames(shared,group,k)
    cars=inputs.cars(group,k).loc[shared['keys']]
    y=cars.incident.to_numpy(bool)
    assert np.array_equal(y,d['typ']!=0)
    full=group[0]=='D'
    J,parts,W,det,g1,g3,p=action_probes(ag,read,full,d['obs'],d['action'])
    err=np.abs(det.numpy()-d['action']).max(1)
    jerr=abs(p.numpy()-d['joint_probs']).max(1)
    ok=(err<.002)&(jerr<.001)
    # Measure at the actual deterministic Actor mean, independent of outcome labels.
    _,_,_,a,da,db,_=action_probes(ag,read,full,d['obs'])
    paired(gm,'fixed_actor',a,da,db)
    J=J.double().numpy()
    assert np.isfinite(J).all() and J.min()>=0 and J.max()<=1+1e-6
    terms=parts.double().numpy()
    gap=J[:,3]-J[:,1]
    resid=abs(gap-terms[:,1:].sum(1))
    assert resid.max()<5e-7
    ix=np.unique(d['cluster'],return_inverse=True)[1]
    nearobj=d['obs'][:,8:225].reshape(-1,31,7)
    near=np.any((nearobj[...,2]>0)&(np.linalg.norm(nearobj[...,:2],axis=-1)*50<=15),1)
    band=(d['initial']>=25)&(d['initial']<50)
    stats=[]
    def segment(sel,label,kind='cohort'):
        m=int(sel.sum())
        if not m:return
        y1=y[sel]
        j=J[sel]
        e=(j-y1[:,None])**2
        u,v=terms[sel,1],terms[sel,2]
        mass=abs(u)+abs(v)
        a=gap[sel]
        r=dict(kind=kind,scope=label,vehicles=m,incidents=int(y1.sum()),rate=y1.mean(),
               scenes=len(np.unique(ix[sel])),gap=a.mean(),gap_abs=abs(a).mean(),gap_sd=a.std(),
               p10=np.quantile(a,.1),median=np.median(a),p90=np.quantile(a,.9),positive_gap=int((a>0).sum()),
               w1=W[sel,1].double().mean().item(),w3=W[sel,3].double().mean().item(),
               term1=u.mean(),abs1=abs(u).mean(),term2=v.mean(),abs2=abs(v).mean(),
               opposite_n=int((u*v<0).sum()),opposite_rate=(u*v<0).mean(),
               cancel=1-abs(u+v).sum()/mass.sum() if mass.sum()>0 else np.nan,
               bs2_minus_1=(e[:,2]-e[:,1]).mean(),bs3_minus_2=(e[:,3]-e[:,2]).mean())
        if kind=='cohort':
            for idx in (0,1,2,3):
                r[f'J{idx}_mean']=j[:,idx].mean()
                r[f'J{idx}_bs']=e[:,idx].mean()
                r[f'J{idx}_ap']=ap(y1,j[:,idx],np.ones(m))
            den=wboot@aggregate(ix[sel],np.ones(m))
            for l,h in ((1,3),(1,2),(2,3),(0,1),(0,3)):
                diff=e[:,h]-e[:,l]
                draws=wboot@aggregate(ix[sel],diff)
                interval(r,f'bs{h}_minus_{l}',diff.mean(),draws/np.where(den>0,den,np.nan))
        if label=='all':
            diff=(J[:,3]-y)**2-(J[:,1]-y)**2
            r.update(mismatch=int((~ok).sum()),mismatch_incidents=int(y[~ok].sum()),
                     bad_actions=int((err>=.002).sum()),actor_max=err.max(),actor_mean=err.mean(),
                     joint_max=jerr.max(),identity_max=resid.max(),bs_diff_including_all=diff.mean(),
                     influence_exclusion=diff[ok].mean()-diff.mean())
        stats.append(r)
    segment(ok,'all')
    for label,mask in [('near',near),('far',~near),('25-50',band),('other',~band)]:
        segment(ok&mask,label)
    for label,mask in [('safe',cars.safe_success.to_numpy(bool)),('incident',y),('timeout',cars.dnf.to_numpy(bool))]:
        segment(ok&mask,label,'outcome')
    for idx in (0,1,3):
        for b in range(10):
            mask=ok&(np.minimum(9,(J[:,idx]*10).astype(int))==b)
            stats.append(dict(kind='calibration',scope=f'J{idx}',bin_left=b/10,vehicles=mask.sum(),
                              incidents=y[mask].sum(),prediction=J[mask,idx].mean() if mask.any() else None,
                              rate=y[mask].mean() if mask.any() else None))
    return stats
