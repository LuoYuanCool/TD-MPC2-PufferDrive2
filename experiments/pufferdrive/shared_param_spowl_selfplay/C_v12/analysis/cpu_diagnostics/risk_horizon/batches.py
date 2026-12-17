from shared import *
from risks import paired,path,action_probes

def sample(saved):
    r=saved['replay']
    all_spans=np.asarray(r['spans'],np.int64)
    all_spans=all_spans[all_spans[:,0]>=r['total_rows']-r['capacity']]
    pick=np.random.default_rng(SEED).choice(len(all_spans),min(2048,len(all_spans)),replace=False)
    spans=all_spans[np.sort(pick)]
    assert (spans.sum(1)<=r['total_rows']).all()
    old=OUT.parent/'nodes'/f"{saved['group']}_{saved['gradient_updates']}"/'ids.csv'
    if old.exists():
        ids=pd.read_csv(old)
        assert np.array_equal(ids.absolute_start,spans[:,0]) and np.array_equal(ids.actions,spans[:,1]-1)
    return spans

def angle_summary(r,key,old,new):
    x=old.double()
    y=new.double()
    r[key+'_H3_norm']=float(x.norm())
    r[key+'_H1_norm']=float(y.norm())
    r[key+'_delta_norm']=float((x-y).norm())
    r[key+'_relative']=float((x-y).norm()/x.norm()) if x.norm() else None
    r[key+'_angle']=tail._angle(x,y)

def batches(ag,read,saved,spans,rows):
    pi=ag.model._pi
    assert not pi.training and not any(x.requires_grad for x in ag.model.parameters())
    with torch.random.fork_rng(devices=[]),torch.enable_grad():
        torch.random.default_generator.manual_seed(SEED)
        pi.requires_grad_(True)
        try:
            for no,abs_ix in enumerate(tail._window_indices(saved['replay'],spans),1):
                one(ag,read,saved,abs_ix,no,rows)
        finally:
            pi.requires_grad_(False)

def one(ag,read,saved,abs_ix,no,rows):
    full=saved['spec']['risk_bptt']
    assert saved['spec']['reward_bptt'] and full==(saved['group'][0]=='D')
    z,v,clean,m,n=tail._starts(ag,saved['replay'],abs_ix,False)
    a,info=ag.model.pi(z,None)
    tape=[torch.randn_like(a) for _ in range(3)]
    # Only the original H3 reward draws Q members, in exactly tail.py's RNG order.
    jd,jt,jp,_,_=tail._path(ag,read,z,a,tape,v,clean,True,risk=full)
    if not full:
        _,_,jp,_,_=tail._path(ag,read,z,a,tape,v,clean,False,reward=False)
    keep=(v&clean).flatten()
    j,parts,w=path(ag,read,z,a,full,tape,keep)
    torch.testing.assert_close(jp.flatten(),j[:,3],rtol=1e-6,atol=2e-7)
    count=int(v.sum())
    rho=ag.cfg.rho**torch.arange(v.shape[0])
    weight=(rho/len(rho)/v.sum(1).clamp_min(1))[:,None].expand_as(v)
    def reward_mean(x):
        return torch.where(v,x.reshape_as(v)*weight,0.).sum()
    reward=reward_mean(ag.scale(jd+m.reshape(-1,1)*jt))
    entropy=ag.cfg.entropy_coef*reward_mean(info['scaled_entropy'])
    lam=saved['pid_readings']['lambda_eff']
    bp=saved['calibration']['b_P']
    budget=saved['pid_readings']['d_k']
    if saved['gradient_updates']<=100000: assert lam==0
    coef=lam/((1+lam)*bp)
    params=tuple(ag.model._pi.parameters())
    def gradients(obj):
        g=torch.autograd.grad(obj,(a,*params),retain_graph=True)
        return g[0].flatten(),torch.cat([x.flatten() for x in g[1:]])
    risk={};tot={};values={}
    for h in [1,3]:
        value=torch.where(v,j[:,h].reshape_as(v),0.).sum()/count
        values[h]=value.item()
        risk[h]=gradients(value)
        tot[h]=gradients((-reward-entropy+lam*(value/bp-budget))/(1+lam))
    for i,space in enumerate(['action','actor']):
        p1,p3=risk[1][i],risk[3][i]
        l1,l3=tot[1][i],tot[3][i]
        assert all(torch.isfinite(x).all() for x in (p1,p3,l1,l3))
        diff=(l1-l3)-coef*(p1-p3)
        assert diff.abs().max()<1e-6
        if lam==0: assert torch.equal(l1,l3)
        r=dict(row='gradient',scope='reparameterized',batch=no,space=space,windows=v.shape[1],lives=n,
               n=count,clean=int(keep.sum()),tail1=int((w[:,1]>0).sum()),tail3=int((w[:,3]>0).sum()),
               J1=values[1],J3=values[3],reward=reward.item(),entropy=entropy.item(),
               lambda_eff=lam,b_P=bp,scale=float(saved['scale']['value']),d_k=budget,
               direct_error=float(diff.abs().max()),reference_error=float((jp.flatten()-j[:,3]).abs().max().detach()))
        angle_summary(r,'risk',p3,p1)
        angle_summary(r,'weighted_risk',coef*p3,coef*p1)
        angle_summary(r,'loss',l3,l1)
        ref=OUT.parent/'nodes'/f"{saved['group']}_{saved['gradient_updates']}"/'tail.csv'
        if ref.exists():
            prev=pd.read_csv(ref)
            rec=prev[(prev.batch==no)&(prev.space==space)].iloc[0]
            assert rec.valid==count and rec.clean==int(keep.sum())
            r['archived_J3_diff']=values[3]-rec.p_old
            assert abs(r['archived_J3_diff'])<1e-6
            assert abs(r['reward']-rec.reward_scaled)<1e-6
            # Compare with archived FP32 reductions. Angles and relative norms use FP64.
            gr,ge=gradients(reward)[i],gradients(entropy)[i]
            legacy=-(gr+ge)/(1+lam)+coef*p3
            r["archived_norm_diff"]=float(legacy.norm())-rec.loss_norm
            r["fp64_norm_diff"]=r["loss_H3_norm"]-rec.loss_norm
            assert abs(float(p3.norm())-rec.risk_norm)<2e-6
            assert abs(r["archived_norm_diff"])<2e-6, r
        rows.append(r)
        if i==0:
            paired(rows,'reparameterized',a[keep],p1.reshape(-1,2)[keep]*count,p3.reshape(-1,2)[keep]*count,batch=no)

def replay(ag,read,saved,spans,rows):
    # Recover only selected pre-action states, no model-wide replay pass.
    r=saved['replay'];cap=r['capacity']
    f={k:v.numpy() for k,v in r['fields'].items()}
    n=spans[:,1]-1
    t=np.arange(n.sum())-np.repeat(n.cumsum()-n,n)
    ix=(np.repeat(spans[:,0],n)+t)%cap
    nx=(ix+1)%cap
    assert np.array_equal(f['episode'][ix],f['episode'][nx])
    assert np.all(f['collection_world_step'][nx]-f['collection_world_step'][ix]==16)
    v,starts,first,typ,keep=inputs.complete_indices(t,f['native_event'][nx],f['terminated'][nx].astype(bool),
                                                 f['time_limit'][nx],[f['episode'][ix],f['map_id'][ix]])
    assert np.array_equal(keep,f['clean'][ix])
    before=(first[v]-t>=2)&(first[v]-t<=6)&(typ[v]!=0)&keep
    ordinary=(typ[v]==0)&keep
    assert np.allclose(f['task_clock'][ix,0],1-t/90.)
    # Coarsened exact pairs: 10 m, 5 ticks, 2 m/s of signed longitudinal speed.
    dist=f['initial_goal_distance'][ix];remaining=90-t
    speed=100*f['obs'][ix,2]
    cells=np.column_stack([np.floor(dist/10),remaining//5,np.floor(speed/2)]).astype(int)
    rng=np.random.default_rng(SEED)
    control={}
    for j in rng.permutation(np.flatnonzero(ordinary)):
        control.setdefault(tuple(cells[j]),[]).append(j)
    matched=[];comparison=[]
    candidates=np.flatnonzero(before)
    for j in rng.permutation(candidates):
        options=control.get(tuple(cells[j]))
        if options:
            matched.append(j);comparison.append(options.pop())
    if not len(matched):
        rows.append(dict(row='unmatched',scope='replay',n=len(candidates)))
        return
    anchors=np.r_[candidates,comparison]
    inputs_ix=ix[anchors]
    obs=np.concatenate([f[k][inputs_ix] for k in ('obs','condition','task_clock')],-1)
    act=f['action'][nx[anchors]]
    assert np.isfinite(act).all()
    _,_,_,_,g1,g3,_=action_probes(ag,read,saved['spec']['risk_bptt'],obs,act)
    for name,ids in [('pre_2_6_all',candidates),('pre_2_6_matched',matched),('ordinary_matched',comparison)]:
        take=np.isin(anchors,ids)
        paired(rows,name,torch.as_tensor(act[take]),g1[take],g3[take],lives=len(np.unique(v[ids])),
               pool=int(ordinary.sum() if name=='ordinary_matched' else before.sum()),
               speed=speed[ids].mean(),distance=dist[ids].mean(),remaining=remaining[ids].mean())
