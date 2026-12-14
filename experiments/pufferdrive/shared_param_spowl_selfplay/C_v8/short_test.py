"""Disposable tests. The production learner runs in a separate process."""
import json
import torch
from cv8_model import (ROOT,cv4,create_agent,task_scores,member_errors,joint_members,
                       actor_score,task_target,shift, Learner, legal, masked_mean)
from cv8_replay import Replay, L_REF
from C_v7 import cv7_model as old
from C_v7.cv7_replay import Replay as OldReplay,_outcome

BASE=cv4.base
D=ROOT.parent/'C_v7/D/checkpoints'
def load():
    return torch.load(D/'resume_200k.pt',mmap=True,map_location='cpu',weights_only=False)

def one_step():
    reference=None
    records=[]
    for mod,group,cls in ((old,'D',OldReplay), (None,'R',Replay)):
        s=load()
        ag,cfg,_=(mod.create_agent if mod else create_agent)(s['native_layout'],group,compile_flag=False)
        ag.load(s)
        ag.optim.load_state_dict(s['optimizer'])
        ag.pi_optim.load_state_dict(s['policy_optimizer'])
        ag.scale.load_state_dict(s['scale'])
        learner=(mod.Learner if mod else Learner)(ag)
        learner.load_state_dict(s['learner'])
        rep=cls(cfg,200000,90,'D' if mod else ag.mode)
        rep.restore(s['replay'])
        batch=rep.sample()
        assert len(rep.queue)==0
        start,n=rep.episodes[-1]
        td=rep._buffer._storage.get(torch.arange(start,start+n,device=rep._storage_device)%rep.capacity).cpu()
        rep.queue.append(_outcome(td))
        out=rep.pop_outcome(s['total_world_steps'],16)
        before=[p.detach().clone() for p in ag.model.parameters() if not p.is_meta and p.requires_grad]
        BASE.restore_rng(s['rng'])
        stats,_=learner.update(batch,200000,outcome=out,compute_grad_diag=True)
        losses={k:float(v) for k,v in stats.items() if 'loss' in k or k in ('task_td','task_outcome','pi_scale','lambda_eff')}
        delta=torch.cat([(p.detach()-q).flatten() for p,q in zip((p for p in ag.model.parameters() if not p.is_meta and p.requires_grad),before)])
        record=dict(losses=losses,effective_states=len(out[2]),remaining=len(rep.queue),joint_count=learner.joint_count,
                    consumed=rep.counts['vehicles']-s['replay']['outcome_counts']['vehicles'],delta_l2=float(delta.norm()))
        if reference is not None:
            assert record['remaining']==0 and record['consumed']==1 and record['joint_count']==records[0]['joint_count']
            err=float((delta-reference).abs().max())
            le=max(abs(v-records[0]['losses'][k]) for k,v in losses.items())
            assert le<1e-5 and err<1e-6 and record['delta_l2']>0,(le,err)
        reference=delta
        records.append(record)
        del rep,ag,learner,s
    return dict(D=records[0],R=records[1],max_delta_difference=err,max_loss_difference=le,
                sample="same real D200K replay window batch and latest completed first life on independent copies")

def core():
    ref=load()
    ag,cfg,_=create_agent(ref['native_layout'],'C',compile_flag=False)
    rep=Replay(cfg,200000,90,'fixed_length')
    for n in [1,90]:
        rep.queue.append((torch.zeros(n,1126),torch.zeros(n,2),torch.arange(n-1,-1,-1),0,0))
    w=rep.pop_outcome(0,1)[3]
    assert torch.allclose(w,w.new_full((91,),1/(2*L_REF)))
    obs=torch.zeros((7,1126),device=ag.device)
    obs[:,-5:]=1.
    obs[:,-2]=obs.new_tensor([90,90,1,1,1,1,0])/90
    z=ag.model.encode(obs,None).detach()
    a,_=ag.model.pi(z,None)
    logits=ag.predictions(z,a,'task_values',detach=True)
    p=joint_members(ag,z,logits)
    assert torch.allclose(p[:,:6].sum(-1),torch.ones_like(p[:,:6,0]))
    assert not p[:,6].any() and not p[:,2:6,1:90].any()
    sg,safe,po=task_scores(ag,z,a)
    assert torch.equal(po,p.mean(0))
    packed=obs.new_zeros((7,9))
    packed[:,5]=1
    packed[[0,2,3],0]=1
    packed[2:,3]=1
    packed[3,7]=1
    packed[4,7]=2
    nxt=z.clone()
    nxt[:,-1]=(nxt[:,-1]-1/90).clamp_min(0)
    with torch.no_grad():
        y=task_target(ag,nxt,a.detach(),packed)
    assert y.argmax(-1)[[0,2,3,4,5]].tolist()==[0,0,90,91,92]
    assert y[1,0]==0 and torch.allclose(y.sum(-1),torch.ones_like(y[:,0]))
    dist=torch.zeros_like(po)
    dist[0,88]=1
    assert shift(dist)[0,89]==1 and ag.goal_weights[0]==1
    assert torch.allclose((y[1,:90]*ag.goal_weights).sum(),ag.gamma_goal*task_scores(ag,nxt,a.detach())[0][1],atol=1e-6)
    errors=member_errors(ag,z,logits,y)
    delta=(errors[:,:6]+(y*p.clamp_min(1e-30).log()).sum(-1)[:,:6]).abs().amax(1)
    assert (delta<2e-6).all() and (errors[:,6]==0).all()
    g=torch.autograd.grad(errors.sum(),logits,retain_graph=True)[0]
    assert not g[:,6].any() and not g[:,3:6,4:].any() and g.isfinite().all()
    assert g[:,2,:4].abs().sum()>0
    clean=sg.new_tensor([[1],[0],[1],[1],[0],[1],[0]])
    drive=ag.model.Q(z,a,None,return_type='avg',detach=True)
    goal=clean*sg
    raw=actor_score(drive,goal,clean,'joint')
    new=actor_score(drive,goal,clean,'half_clean_drive')
    assert torch.equal(raw,new)
    def grad(t):
        loss=ag.scale(t[:6]).mean()/1.3
        return torch.cat([x.flatten() for x in torch.autograd.grad(loss,ag.model._pi.parameters(),retain_graph=True)])
    gc,gp,gg,ge=map(grad,[drive*clean,drive*(1-clean),goal,new])
    err=float((ge-(.5*gc+gp+gg)).abs().max())
    assert err<1e-6 and gg.norm()>0
    return dict(conditional_ce_errors_per_head=delta.tolist(),first_last_failure_timeout=True,
                invalid_prob_and_grad_zero=True,actor_gradient=float(gg.norm()),E_max_error=err,
                A_weight_sum=float(w.sum()),L_ref=L_REF)

if __name__=='__main__':
    BASE.enforce_strict_fp32(1,label="C_v8 disposable copies")
    data=core()
    print('Task and gradient tests',data,flush=True)
    data['resume']=one_step()
    BASE.atomic_write_json(ROOT/'reports/short_test.json',data)
    print(data['resume'],flush=True)
