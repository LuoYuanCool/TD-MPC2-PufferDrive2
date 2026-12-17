"""Paired analysis at a fixed target action, grouped by source and update."""
import numpy as np
import torch
import torch.nn.functional as F
from inputs import SEED
from network import PHYSICAL, actor, risks, safety_members

EPS = 1e-7
HEADS = ('task','cost')


def blocks(v):
    # Keep each first life within one chunk.
    ends = np.r_[np.flatnonzero(v[1:]!=v[:-1])+1,len(v)]
    cur = 0
    while cur<len(v):
        end = ends[np.searchsorted(ends,cur+1024,side='right')-1]
        assert end>cur
        yield slice(cur,end)
        cur = end


def derivatives(ag,z,action):
    a = action.detach().requires_grad_(True)
    p = risks(ag,z,a)
    g = torch.stack([torch.autograd.grad(x.sum(),a)[0] for x in p],1)
    return torch.stack(p,-1).detach().numpy(),g.numpy()


def verify(ag,z,a,grad):
    # Centered derivative of the smooth heads in their input coordinates.
    # Float64 functional evaluations for a small local check, no parameter writes.
    def predict(model,x):
        return torch.func.functional_call(model, {k: v.double() for k,v in model.named_parameters()}, (x,))
    def evaluate(a):
        x = torch.cat([z.double(),a],-1)
        t = predict(ag.model.task_values,x)
        legal = (ag.bins < (z[:,-1:]*90).round()) | (ag.bins>=90)
        pt = t.masked_fill(~legal,-torch.inf).softmax(-1).mean(0)[:,90:92].sum(-1)
        pc = predict(ag.model.cost_values,x)[...,0].sigmoid().mean(0)
        return torch.stack((pt,pc),1)
    h = 1e-5
    eye = torch.eye(2,dtype=torch.float64)*h
    fd = torch.stack([(evaluate(a.double()+e)-evaluate(a.double()-e))/(2*h) for e in eye],2)
    err = (fd-torch.as_tensor(grad)).abs()
    assert torch.allclose(fd,torch.as_tensor(grad).double(),atol=2e-5,rtol=1e-3),err.max()
    return dict(fd_h=h,fd_n=len(a),fd_abs_max=float(err.max()),fd_abs_mean=float(err.mean()))


def forward(ag,read,d):
    obs, v,t = d['obs'],d['v'],d['tick']
    n = len(v)
    assert np.isfinite(obs).all() and np.all(obs[:,-2]>.5/90) and np.all(t<=d['first'])
    assert np.allclose(obs[:,-2],(90-t)/90.)
    # Consecutive target history, no gaps even for sparse R references.
    cont = np.r_[False,(v[1:]==v[:-1]) & (np.diff(t)==1)]
    history = np.arange(n)-np.maximum.accumulate(np.where(~cont,np.arange(n),0))
    nh = min(int(history.max()),3)+1
    y = np.full((n,nh,7),np.nan)
    ge = np.zeros((n,2,2))
    ga = np.zeros_like(ge)
    mean = np.zeros((n,2))
    check = {}
    for sl in blocks(v):
        z = ag.model.encode(torch.from_numpy(obs[sl]),None)
        det = actor(ag,z)
        mean[sl] = det.numpy()
        a = torch.from_numpy(d['action'][sl]) if 'action' in d else det
        assert torch.isfinite(a).all() and a.abs().max()<=1.00001
        b = y[sl]
        b[:,0,:2],ge[sl] = derivatives(ag,z,a)
        if sl.start==0:
            size = min(len(a),24)
            check.update(verify(ag,z[:size],a[:size],ge[sl][:size]))
            direct = safety_members(ag,z,a,detach=True)[0].mean(0).squeeze(-1)
            assert np.array_equal(direct.numpy(),b[:,0,1])
        if not torch.equal(det,a):
            _,ga[sl] = derivatives(ag,z,det)
        else:
            ga[sl] = ge[sl]
        with torch.no_grad():
            # h at u is h-1 at u-1 advanced once with a_{u-1}.
            roll = z
            for h in range(nh):
                ix = torch.from_numpy(np.flatnonzero(history[sl]>=h))
                if not len(ix):
                    continue
                if h:
                    nxt = ag.model.next(roll[ix-1],a[ix-1],None)
                    roll = torch.zeros_like(z)
                    roll[ix] = nxt
                    assert torch.allclose(nxt[:,PHYSICAL:],z[ix,PHYSICAL:],atol=2e-6)
                r,act = roll[ix], a[ix]
                if h or sl.start==0:
                    prob = torch.stack(risks(ag,r,act),-1).numpy()
                    if h==0:
                        assert np.array_equal(prob,b[:,0,:2])
                    b[ix.numpy(),h,:2] = prob
                if read is not None:
                    drive, p = read(r,act)
                    b[ix.numpy(),h,2:5] = torch.cat([p[:,2:].sum(-1,keepdim=True),p[:,1:2],drive],-1).numpy()
                dynamic,real = r[:,:PHYSICAL],z[ix,:PHYSICAL]
                b[ix.numpy(),h,5] = ((dynamic-real).norm(dim=-1)/real.norm(dim=-1)).numpy()
                b[ix.numpy(),h,6] = (1-F.cosine_similarity(dynamic,real,dim=-1)).clamp_min(0).numpy() if h else 0.
    assert np.isfinite(ge).all() and np.isfinite(ga).all()
    assert np.array_equal(np.isfinite(y[:,:,0]),history[:,None]>=np.arange(nh))
    if 'action' in d:
        err = np.abs(d['action']-mean)
        check.update(actor_max=float(err.max()), actor_mean=float(err.mean()))
    if 'joint_probs' in d:
        with torch.no_grad():
            rp = torch.cat([read(ag.model.encode(torch.from_numpy(obs[s]),None),
                                 torch.from_numpy(d['action'][s]))[1] for s in blocks(v)])
        check.update(joint_max=float(np.abs(rp.numpy()-d['joint_probs']).max()),
                     drive_max=float(abs(y[:,0,4]-d['drive_pred']).max()))
        assert max(check['joint_max'],check['drive_max'])<.001, check
    return y,ge,ga,mean,history,check


def ci(clusters,values,weight=None):
    """Joint paired percentile intervals, 20k cluster draws, ratio recomputed."""
    _,idx = np.unique(clusters,return_inverse=True)
    m = int(idx.max()+1)
    w = np.ones(len(idx)) if weight is None else weight
    terms = np.stack([np.bincount(idx,weights=x*w) for x in [np.ones(len(idx)),*values.values()]],1)
    rng = np.random.default_rng(SEED)
    samples = []
    for start in range(0,20000,400):
        k = rng.integers(0,m,(400,m))
        count = np.bincount((k+m*np.arange(400)[:,None]).ravel(),minlength=m*400).reshape(400,m)
        res = count@terms
        samples.append(res[:,1:]/res[:,:1])
    lo,hi = np.quantile(np.vstack(samples),(.025,.975),axis=0)
    return {k+suffix:val for suffix,a in [('_lo',lo),('_hi',hi)] for k,val in zip(values,a)}


def ap(y,p,w):
    # Non-interpolated area, one precision value per tied score.
    if np.unique(y).size<2:
        return np.nan
    j = np.argsort(-p)
    ends = np.r_[np.flatnonzero(np.diff(p[j])),len(p)-1]
    tp = (w[j]*y[j]).cumsum()[ends]
    return (np.diff(np.r_[0,tp])*tp/w[j].cumsum()[ends]).sum()/tp[-1]


def calibration(records,d,y,sel,label):
    v = d['v'][sel]
    if not len(v):
        return
    w = 1./np.bincount(v)[v]
    p = y[sel,0,:2]
    truth = (d['typ'][sel]!=0).astype(float)
    avg = lambda a: np.average(a,weights=w)
    base = dict(scope=label,vehicles=len(np.unique(v)),frames=len(v),
                vehicles_positive=int(round(w@truth)),frames_positive=int(truth.sum()),rate=avg(truth),
                abs_gap=avg(np.abs(p[:,0]-p[:,1])))
    for j,name in enumerate(HEADS):
        x = p[:,j]
        base.update({name+'_pred':avg(x),name+'_brier':avg((x-truth)**2),name+'_auprc':ap(truth,x,w)})
        for k in range(10):
            mask = np.minimum((x*10).astype(int),9)==k
            def stat(a):
                return np.average(a[mask],weights=w[mask]) if mask.any() else np.nan
            records['bins'].append(dict(scope=label,head=name,left=k/10,frames=int(mask.sum()),
                                        vehicles=len(np.unique(v[mask])),mass=w[mask].sum(),
                                        positives=int(truth[mask].sum()),pred=stat(x),actual=stat(truth)))
    diff = (p[:,1]-truth)**2-(p[:,0]-truth)**2
    base.update(cost_minus_task=avg(diff),**ci(d['cluster'][sel],{'cost_minus_task':diff},w))
    records['calibration'].append(base)


def gradients(g,scope,coords,actions):
    n = np.linalg.norm(g,axis=-1)
    valid = (n>EPS).all(1)
    cos = (g[valid,0]*g[valid,1]).sum(1)/n[valid].prod(1)
    angle = np.degrees(np.arccos(np.clip(cos,-1,1)))
    row = dict(scope=scope,coords=coords,frames=len(n),eps=EPS,defined=int(valid.sum()),
               cos_negative=int((cos<0).sum()),negative_rate=(cos<0).mean() if len(cos) else np.nan,
               median_angle=np.median(angle) if len(angle) else np.nan)
    for j,name in enumerate(HEADS):
        row[name+'_norm_mean'] = n[:,j].mean()
        row[name+'_norm_median'] = np.median(n[:,j])
        row[name+'_zero'] = int((n[:,j]<=EPS).sum())
    for j,k in enumerate(('long','steer')):
        val = g[:,:,j]
        for i,name in enumerate(HEADS):
            row[k+'_'+name+'_zero'] = int((np.abs(val[:,i])<=EPS).sum())
        ok = (np.abs(val)>EPS).all(1)
        row[k+'_defined'] = int(ok.sum())
        row[k+'_opposite'] = int((val[ok].prod(-1)<0).sum())
        row[k+'_rate'] = row[k+'_opposite']/ok.sum() if ok.any() else np.nan
        row[k+'_saturated'] = int((abs(actions[:,j])>=.99).sum())
    return row


def strata(d,common):
    """Before-action proximity. C_v9 threshold, no future event in selection."""
    raw = d['obs']
    p = raw[:,8:225].reshape(-1,31,7)
    distance = np.linalg.norm(p[:,:,:2],axis=-1)*50
    near = np.where(p[:,:,2]>0,distance,np.inf).min(1)<=15
    speed = raw[:,2]*100
    # Coarsened exact matching, no reuse. Random in each joint cell.
    cell = np.stack((np.floor(d['initial']/10), (90-d['tick'])//5, np.floor(speed/2)),1)
    idx = np.flatnonzero(common)
    rng = np.random.default_rng(SEED)
    rng.shuffle(idx)
    groups = {}
    for i,c in zip(idx,cell[idx].astype(int)):
        groups.setdefault(tuple(c),([],[]))[int(near[i])].append(i)
    pick = np.zeros(len(near),bool)
    for a,b in groups.values():
        n = min(len(a),len(b))
        pick[a[:n]+b[:n]] = True
    return near,pick,speed


def describe(records,d,source,ag,read,contrast=False,**size):
    y,ge,ga,det,history,checks = forward(ag,read,d)
    own = source in ('fixed_start','fixed_R_reference')
    if own and 'action' in d:
        assert checks['actor_max']<.002 and checks['actor_mean']<2e-5,checks
    if not own:
        checks.pop('actor_mean',None)
        checks.pop('actor_max',None)
    v,t,event = d['v'],d['tick'],d['event']
    actual = (d['typ']!=0).astype(float)
    valid = t>=0
    common = history>=3
    early = (event!=0)&(t<3)
    summary = dict(vehicles=len(np.unique(v)), clusters=len(np.unique(d['cluster'])),frames=len(v),
                   starts=int((t==0).sum()),first_events=int((event!=0).sum()),early_0_2=int(early.sum()),
                   early_collision=int((early&(event==1)).sum()),early_offroad=int((early&(event==2)).sum()),
                   common_frames=int(common.sum()),common_incidents=int((common&(event!=0)).sum()),
                   actions='logged' if 'action' in d else 'recomputed_det',**checks,**size)
    records['coverage'].append(summary)
    selections = [(t==0,'first')]
    if t.max()>0:
        selections.append((valid,'within_car'))
    for mask, name in selections:
        if not mask.any():
            continue
        calibration(records,d,y,mask,name)
        for coords,g,a in [('normalized',ge,d.get('action',det)),
                           ('actor_normalized',ga,det), ('actor_pretanh',ga*(1-det[:,None,:]**2),det)]:
            records['action_gradients'].append(gradients(g[mask],name,coords,a[mask]))
    if not common.any():
        return
    near,matched,speed = strata(d,common)
    if contrast and source=="replay" and read is not None:
        horizon_ci(records,d,y,common,near,matched)
    for h in range(4):
        available = history>=h
        task,cost = [(y[:,h,j]-actual)**2 for j in range(2)]
        rt,rc = [(y[:,0,j]-actual)**2 for j in range(2)]
        dt,dc = task-rt,cost-rc
        def add(mask,scope,kind='roll',**extra):
            n = int(mask.sum())
            base = dict(h=h,scope=scope,frames=n,vehicles=len(np.unique(v[mask])),
                        incidents=int(((event!=0)&mask).sum()),positive=int(actual[mask].sum()),
                        near=int(near[mask].sum()),**extra)
            if not n:
                records[kind].append(base)
                return
            avg = lambda a: float(a[mask].mean())
            base.update(speed=avg(speed),initial=avg(d['initial']),remaining=avg(90-t),rate=avg(actual),
                        real_task=avg(rt),real_cost=avg(rc),roll_task=avg(task),roll_cost=avg(cost),
                        delta_task=avg(dt),delta_cost=avg(dc),delta_cost_minus_task=avg(dc-dt),
                        real_gap=avg(rc-rt),roll_gap=avg(cost-task),
                        task_drift=avg(np.abs(y[:,h,0]-y[:,0,0])),cost_drift=avg(np.abs(y[:,h,1]-y[:,0,1])),
                        physical_normalized=avg(y[:,h,5]),physical_cos_dist=avg(y[:,h,6]))
            if read is not None:
                for j,term,truth in [(2,'incident',event!=0),(3,'safe_goal',(event==0)&d['goal']),
                                     (4,'drive',d['drive'])]:
                    if term=='drive' and not np.isfinite(truth).all():
                        continue
                    for col,hh in [('real',0),('roll',h)]:
                        x = y[:,hh,j]
                        base[f'{col}_{term}_mean'] = avg(x)
                        base[f'{col}_{term}_err'] = avg(np.abs(x-truth) if j==4 else (x-truth)**2)
                    base[term+'_truth'] = avg(truth)
                    base['delta_'+term] = base['roll_'+term+'_err']-base['real_'+term+'_err']
            if h==3 and scope=='common' and kind=='roll':
                vals = dict(delta_task=dt[mask],delta_cost=dc[mask],
                            delta_cost_minus_task=(dc-dt)[mask],roll_gap=(cost-task)[mask])
                base.update(ci(d['cluster'][mask],vals))
            records[kind].append(base)
        add(available,'available')
        add(common,'common')
        add(available&early,'first_3_actions')
        for mode,pick in [('unmatched',common),('matched',matched)]:
            for level,m in [('near',near),('far',~near)]:
                add(pick&m,mode,'interaction',level=level,pool=int((common&m).sum()))
        lead = d['first']-t
        for typ,label in [(1,'collision'),(2,'offroad')]:
            for lo,hi in [(0,0),(1,1),(2,2),(3,3),(4,6)]:
                m = (lead>=lo)&(lead<=hi)&(d['typ']==typ)
                for scope,sel in [('available',available),('common',common)]:
                    add(m&sel,scope,'windows',event_type=label,lead=f'{lo}-{hi}')


def horizon_ci(records,d,y,common,near,matched):
    """Cluster paired H3 minus H0/H1. Match once, then resample whole maps."""
    ids,idx = np.unique(d['cluster'][common],return_inverse=True)
    hi = near[common]
    keep = matched[common]
    groups = [np.ones(len(idx),bool), hi, ~hi, hi&keep, (~hi)&keep]
    names = ['all','near','far','matched_near','matched_far']
    terms = np.stack([(y[common,:,col]-target[common,None])**2 for col,target in
                      enumerate([d['typ']!=0,d['typ']!=0,d['event']!=0,(d['event']==0)&d['goal']])],-1)
    features = np.column_stack((np.ones(len(idx)),terms[:,3]-terms[:,0],terms[:,3]-terms[:,1]))
    stats = np.zeros((len(ids),len(groups),features.shape[1]))
    for j,g in enumerate(groups):
        np.add.at(stats[:,j],idx[g],features[g])
    def ratios(s):
        scores = s[:,:,1:]/s[:,:,:1]
        return np.concatenate([scores,scores[:,1:2]-scores[:,2:3],scores[:,3:4]-scores[:,4:5]],1)
    raw = ratios(stats.sum(0,keepdims=True))[0]
    rng = np.random.default_rng(SEED)
    m = len(ids)
    draws = []
    for _ in range(50):
        j = rng.integers(0,m,(400,m))
        w = np.bincount((j+m*np.arange(400)[:,None]).ravel(),minlength=m*400).reshape(400,m)
        draws.append(ratios((w@stats.reshape(m,-1)).reshape(400,*stats.shape[1:])))
    low,high = np.quantile(np.concatenate(draws),[.025,.975],axis=0)
    for j,name in enumerate(names+['near_minus_far','matched_near_minus_far']):
        for col,term in enumerate(['task','cost','incident','safe_goal']*2):
            g = groups[j] if j<len(groups) else groups[1 if j==5 else 3]
            b = groups[2 if j==5 else 4] if j>=5 else None
            records['horizon_contrasts'].append(dict(scope=name,frames=int(g.sum()),maps=len(np.unique(idx[g])),
                comparison_frames=int(b.sum()) if b is not None else None, comparison='H3-H0' if col<4 else 'H3-H1',
                term=term,delta=raw[j,col],low=low[j,col],high=high[j,col]))
