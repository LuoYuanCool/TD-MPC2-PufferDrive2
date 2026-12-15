"""Disposable CUDA check from the parent. No RNG, models, episodes or counters leave the process."""
import io
from tempfile import TemporaryDirectory
import numpy as np
import torch
from cv11_model import ROOT, cv4, create_agent, policy_actions, Replay, Collector, vec, task_scores, safety_members
from train import restore_agent, route_spec, CV6Env
from imagination import integrate
base=cv4.base

def events():
    names=['first_goal','incident_then_drive','same_frame','prior_incident','last_action_goal','clean_timeout','drive_task_risk_tail']
    # Constant unit process reward, tail Q=2, task=.8, risk=.25.
    classes=torch.tensor([[1,2,3,0,0,0,0],[0,0,0,1,1,0,0],[0,1,0,0,0,0,0]])
    clean=torch.tensor([1,1,1,0,1,1,1.])[:,None]
    left=torch.tensor([8,8,8,8,2,1,8])[:,None]
    probs=torch.nn.functional.one_hot(classes,4).float()
    one=torch.ones_like(clean)
    steps=[(one,p,left>i+1) for i,p in enumerate(probs)]
    ret=torch.cat(integrate(steps,left>0,clean,lambda:(2*one,.8*one,.25*one)),1)
    full=1+.95+.95**2
    truth=torch.tensor([[1,1,0],[full,0,1],[1,0,1],[1.95,0,0],[1.95,.99,0],[1,0,0],[full+2*.95**3,.8*.99**3,.25]])
    torch.testing.assert_close(ret,truth)
    assert ((ret[:,2]>=0)&(ret[:,2]<=1)).all()
    return dict(zip(names,ret.tolist()))

def restore(saved,initial):
    spec=route_spec('D')
    cfg0,_=cv4.load_spowl_cfg_and_safety(lr=spec['learning_rate'],compile_flag=True,seed=1)
    env=CV6Env(cfg0.drive_map_dir,16,1,cfg0.drive_workers,evaluation=False,route='Global')
    ag,cfg,_=create_agent(env.envs[0],'D')
    col=Collector(env)
    rep=Replay(cfg,200000,90,'fixed_length')
    learner=restore_agent(ag,spec,saved,initial)
    rep.restore(saved['replay'])
    col.restore(saved['collector'])
    env.restore(saved['simulator'])
    base.restore_rng(saved['rng'])
    return ag,learner,rep,env,col

def paired(ag,l,batch):
    obs,act,rew,pk,_=batch
    z=ag.model.encode(obs,None)
    out=ag.predictions(z[:-1],act,'cost_values')
    assert torch.autograd.grad(out.mean(),z,allow_unused=True)[0] is None
    assert torch.autograd.grad(ag.predictions(z[:-1],act,'cost_heads').mean(),z)[0].norm()>0
    ag.model.train()
    ag.model.target_task_values.eval()
    ag.model.target_cost_values.eval()
    params=l.pi_params
    state=base.rng_state()
    configs={}
    def test(group):
        base.restore_rng(state)
        spec=route_spec(group)
        l.which=spec['reward_bptt'],spec['risk_bptt']
        (r,p),_,v,_,_=l.objectives(z,pk,update_scale=False)
        loss=(r+.3*(p-l.pid.readings['d_k']))/1.3
        assert ((v[-1]>=0)&(v[-1]<=1+1e-6)).all()
        other=[t for t in ag.model.parameters() if not t.is_meta and t.requires_grad and id(t) not in set(map(id,params))]
        forbidden=torch.autograd.grad(loss,other,retain_graph=True,allow_unused=True)
        assert all(x is None for x in forbidden)
        assert all(not t.requires_grad for t in l.online.read.parameters())
        return torch.cat(v,-1).detach(),loss.detach(),vec(loss,params),vec(r,params),torch.cuda.get_rng_state()
    for g in 'ABCD': configs[g]=test(g)
    a,b,c,d=(configs[g][2] for g in 'ABCD')
    err=(d-b-c+a).abs().max()
    assert err<1e-5 and (b-a).norm()>1e-9 and (c-a).norm()>1e-9
    assert all(torch.equal(q[4],configs['D'][4]) for q in configs.values())
    diff=[max(float((q[j]-configs['D'][j]).abs().max()) for q in configs.values()) for j in (0,1)]
    zero=max(float((configs[i][3]-configs[j][3]).abs().max()) for i,j in [('D','B'),('C','A')])
    assert max(*diff,zero)<1e-6
    base.restore_rng(state)
    x,pair,v,loc,paths=l.objectives(z,pk,both=True,update_scale=False)
    assert torch.equal(torch.cuda.get_rng_state(),configs['D'][4])
    torch.testing.assert_close(vec((x[0]+.3*(x[1]-l.pid.readings['d_k']))/1.3,params),d)
    assert all(torch.equal(i,j) for i,j in zip(*paths))
    base.restore_rng(state)
    _,_,v,loc,_=l.objectives(z,pk,horizon=0,update_scale=False)
    valid,action,*_=loc
    base.restore_rng(state)
    inp=torch.where(valid,z.detach(),0.)
    act0,_=ag.model.pi(inp,None)
    drive=ag.model.Q(inp,act0,None,return_type='avg',detach=True)
    sg=task_scores(ag,inp,act0)[0]
    risk=safety_members(ag,inp,act0,detach=True)[0].mean(0)
    clean=torch.cat([pk[...,5:6],pk[-1:,:,8:9]],0)
    expected=torch.cat([drive,clean*sg,clean*risk],-1)*valid
    torch.testing.assert_close(torch.cat(v,-1),expected)
    # The readouts use only detached, real states and actions.
    l.online.update(z,act,pk,rew)
    assert all(t.grad is None for t in ag.model.parameters())
    assert all(t.grad is None for t in l.online.read.parameters())
    ag.model.eval()
    return dict(max_abs_values=diff[0],max_abs_loss=diff[1],max_abs_gradient_interaction=float(err),
                reward_path=float((b-a).norm()),risk_path=float((c-a).norm()),lambda_zero_max_abs=zero,
                P_M_isolated=True,immediate_cost_connected=True,actor_only=True,readout_isolated=True,
                shared_rng=True,H0_matches=True,test_lambda=.3)

def sample(ag,l,rep,env,col):
    active=env.active_mask.astype(bool)
    actions=np.zeros((env.size,env.cap,2),dtype='f')
    actions[active]=policy_actions(ag,env.actor_observations()[active],deterministic=False)
    step=env.step_all_agents(actions,np.ones(16,dtype=bool))
    col.observe_and_commit(env,actions,step,rep,None,260016)
    l.pid.refresh(rep.pending,250001)
    data=rep.sample_updates(16,world_step=260016)[0]
    batch=(*rep._prepare_batch(data),(data['initial_goal_distance'][:1,:,None]>=100).to(ag.device))
    stats,_=l.update(batch,250000,outcome=rep.pop_outcome(260016,16),compute_grad_diag=True)
    flat=torch.cat([x.detach().flatten() for n in (ag.model,l.online.read) for x in n.parameters() if not x.is_meta])
    return actions,batch[0].clone(),flat,stats['pi_loss'].clone(),rep.total_rows,l.pid.readings.copy()

def main():
    base.enforce_strict_fp32(1,label='C_v11/short')
    result=dict(events=events())
    state=torch.load(ROOT.parent/route_spec('D')['parent'],mmap=True,map_location='cpu',weights_only=False)
    ag,l,rep,env,col=restore(state,True)
    with torch.random.fork_rng(devices=[ag.device]):
        batch=rep._prepare_batch(rep.sample_updates(1)[0])
        result.update(paired(ag,l,batch))
    env.close()
    del ag,l,rep,env,col,batch
    # Write a full fork once. Check first complete environment tick, first batch
    # and the resulting Adam update on both sides using disposable copies.
    state=torch.load(ROOT.parent/route_spec('D')['parent'],mmap=True,map_location='cpu',weights_only=False)
    ag,l,rep,env,col=restore(state,True)
    with TemporaryDirectory(dir=ROOT/'build') as tmp:
        path=ROOT/'build'/tmp/'probe.pt'
        base.atomic_torch_save(dict(gradient_updates=250000,calibration=state['calibration'],model=ag.model.state_dict(),
            scale=ag.scale.state_dict(),learner=l.state_dict(),optimizer=ag.optim.state_dict(),policy_optimizer=ag.pi_optim.state_dict(),
            readout=l.online.state_dict(),collector=col.save(),simulator=env.save(),replay=rep.save_state(),rng=base.rng_state()),path)
        before=sample(ag,l,rep,env,col)
        env.close()
        del ag,l,rep,env,col,state
        state=torch.load(path,mmap=True,map_location='cpu',weights_only=False)
        ag,l,rep,env,col=restore(state,False)
        after=sample(ag,l,rep,env,col)
        env.close()
        assert np.array_equal(before[0],after[0]) and torch.equal(before[1],after[1]) and before[4:]==after[4:]
        for i in (2,3):
            torch.testing.assert_close(before[i],after[i],atol=1e-6,rtol=1e-6)
        result.update(resume_action_and_batch_match=True,resume_max_abs_weights=float((before[2]-after[2]).abs().max()),
            resume_max_abs_loss=float((before[3]-after[3]).abs()),b_P=l.pid.scale,capacity=rep.capacity)
    print(result)
    base.atomic_write_json(ROOT/'reports/short_test.json',result)

if __name__=='__main__':
    main()
