"""Disposable updates on private copies, independent of the production seed."""
import torch, numpy as np
from cv9_model import ROOT,cv4,targets,create_agent,load_parent,options,errors,two_hot,mc_targets,safety_members,PARENT,Learner
from cv9_replay import Replay,returns
base=cv4.base
base.enforce_strict_fp32(1,label='C_v9 short test')
s=torch.load(PARENT,map_location='cpu',mmap=True,weights_only=False)
assert np.allclose(returns([1,1,0,2]),[1+.997+.997**3,1+.997**2,.997,1])
records={}
for group in 'ABCD':
    fit=torch.load(ROOT/'artifacts'/('init_factor.pt' if group in 'BD' else 'init_direct.pt'),weights_only=False,map_location='cpu')
    ag,cfg,_=create_agent(s['native_layout'],group,compile_flag=False)
    load_parent(ag,s,fit)
    opt=[p for gr in ag.optim.param_groups for p in gr['params']]+list(ag.model._pi.parameters())
    assert len(opt)==len(set(opt)) and set(opt)=={p for p in ag.model.parameters() if p.requires_grad and not p.is_meta}
    a=torch.rand(5,4,1,device=ag.device)
    x=torch.rand_like(a)*70
    c=torch.tensor([0.,0.,1.,1.],device=ag.device)[:,None]
    done=torch.tensor([False,True,False,True],device=ag.device)[:,None]
    q=a*x if ag.factor else x
    prob,hist=targets(ag,c,done,a,x,q)
    assert prob[:,0][1:].tolist()==[0,1,1]
    assert torch.allclose(hist.sum(-1,True),prob if ag.factor else torch.ones_like(c),atol=2e-6)
    diff=float(((hist*ag.support).sum(-1,True)-(c+.997*(~done)*q.mean(0))).abs().max())
    assert diff<1e-5
    v=torch.linspace(0,(1-.997**90)/.003,512,device=ag.device)[:,None]
    assert ((two_hot(v,ag.support)*ag.support).sum(-1,True)-v).abs().max()<1e-5
    learn=Learner(ag,fit['calibration'],fit['history'])
    rep=Replay(cfg,200000,90,'fixed_length')
    rep.restore(s['replay'])
    t=rep._buffer._storage
    # Exercise the complete-life queue using a real recently completed accident episode.
    for start,n in reversed(rep.episodes):
        ix=torch.arange(start,start+n,device=rep._storage_device)%rep.capacity
        td=t.get(ix).cpu().clone()
        if int(td['event'][1:-1].sum()) and n>3: break
    rep.add(td)
    out=rep.pop_outcome(210000,16)
    assert len(out[1][2])==n-1 and len(out[0][2])<n-1
    assert (out[1][2]>0).any()
    learn.pid.refresh(rep.pending,200001)
    learn.pid.refresh(rep.pending,200002)
    assert learn.pid.readings['refreshes']==1
    base.restore_rng(s['rng'])
    stats,diag=learn.update(rep.sample(),200000,outcome=out,compute_grad_diag=True)
    assert all(np.isfinite(float(v)) for v in list(stats.values())+list(diag.values())) and diag['g_C_normalized']>0
    if ag.factor:assert diag['decomposition_error']<1e-5
    for k in range(5):
        stats,_=learn.update(rep.sample(),200001+k)
    assert int(ag.model.actor_update_count)==200006 and torch.isfinite(stats['total_loss'])
    records[group]=dict(moment_error=diff,full=n-1,task=len(out[0][2]),safety=diag,captured=learn._wm_update_captured.graph is not None,
                        pid_refresh=learn.pid.readings['refreshes'],mean_loss=float(stats['total_loss']))
    print(group,records[group])
    del rep,learn,ag,t
base.atomic_write_json(ROOT/'reports/short_test.json',records)
