"""Disposable CUDA check from scratch. No RNG, models, episodes or counters leave the process."""
import io
from tempfile import TemporaryDirectory
import numpy as np
import torch
from cv13_model import B_P, ROOT, cv4, create_agent, policy_actions, Replay, Collector, vec, task_scores, safety_members
from train import warm_start, restore_agent, route_spec, CV6Env
from learner import Learner,integrate
from cv13_replay import short_checks
from time import perf_counter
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

def restore(saved=None):
    spec=route_spec('D1')
    cfg0,_=cv4.load_spowl_cfg_and_safety(lr=spec['learning_rate'],compile_flag=True,seed=1)
    env=CV6Env(cfg0.drive_map_dir,16,1,cfg0.drive_workers,evaluation=False,route='Global')
    ag,cfg,_=create_agent(env.envs[0],'D')
    col=Collector(env)
    rep=Replay(cfg,200000,90,'fixed_length')
    if saved is None:
        return ag,cfg,rep,env,col
    learner=restore_agent(ag,spec,saved)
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
        spec=route_spec(group+'1')
        l.which=spec['reward_bptt'],spec['risk_bptt']
        (r,p),_,v,_,_=l.objectives(z,pk,update_scale=False)
        loss=(r+.3*(p-l.pid.readings['d_k']))/1.3
        assert ((v[-1]>=0)&(v[-1]<=1+1e-6)).all()
        other=[t for t in ag.model.parameters() if not t.is_meta and t.requires_grad and id(t) not in set(map(id,params))]
        forbidden=torch.autograd.grad(loss,other,retain_graph=True,allow_unused=True)
        assert all(x is None for x in forbidden)
        assert all(not t.requires_grad for t in l.online.read.parameters())
        return torch.cat(v,-1).detach(),loss.detach(),vec(loss,params),vec(r,params),torch.cuda.get_rng_state(),vec(p,params)
    for g in 'BD': configs[g]=test(g)
    b,d=(configs[g][2] for g in 'BD')
    err=(d-b-(configs["D"][5]-configs["B"][5])*(.3/1.3)).abs().max()
    for g in "BD":
        torch.testing.assert_close(configs[g][2],(configs[g][3]+.3*configs[g][5])/1.3,atol=1e-6,rtol=1e-5)
        assert configs[g][5].norm()>0
    assert l.pid.scale==154/2048
    assert err<1e-5 and (d-b).norm()>1e-9
    assert all(torch.equal(q[4],configs['D'][4]) for q in configs.values())
    diff=[max(float((q[j]-configs['D'][j]).abs().max()) for q in configs.values()) for j in (0,1)]
    zero=max(float((configs[i][3]-configs[j][3]).abs().max()) for i,j in [('D','B')])
    assert max(*diff,zero)<1e-6
    base.restore_rng(state)
    x,pair,v,loc,paths=l.objectives(z,pk,both=True,update_scale=False)
    assert torch.equal(torch.cuda.get_rng_state(),configs['D'][4])
    torch.testing.assert_close(vec((x[0]+.3*(x[1]-l.pid.readings['d_k']))/1.3,params),d)
    assert all(torch.equal(i,j) for i,j in zip(*paths))
    from entropy13 import measure,actor_start,squashed
    from learner import masked_mean, gradient_metrics
    valid,action,info,*_=loc
    eligible=valid&torch.cat([pk[...,5:6],pk[-1:,:,8:9]],0).bool()
    rng=torch.cuda.get_rng_state()
    for branch in (False,True):
        diag=measure(info,action,paths[int(branch)][2],eligible,valid,params,pair[True][0],.3,l._rho_pi,
                     ag.cfg.entropy_coef,masked_mean,vec)
        assert diag['valid']>0 and diag['risk_valid']>0
        assert gradient_metrics(pair,(True,branch),params,0.)['safety_applied']==0.
    assert torch.equal(torch.cuda.get_rng_state(),rng)
    base.restore_rng(state)
    inp=torch.where(valid,z.detach(),0.)
    exact,_=ag.model.pi(inp,None)
    after=torch.cuda.get_rng_state()
    base.restore_rng(state)
    a13,h=actor_start(ag.model,inp)
    assert torch.equal(a13,exact) and torch.equal(action,exact)
    assert torch.equal(torch.cuda.get_rng_state(),after)
    dm,ds=torch.autograd.grad(h['scaled_entropy'].sum(),(h['mu'],h['log_std']))
    torch.testing.assert_close(dm,-4*a13,atol=2e-6,rtol=1e-5)
    torch.testing.assert_close(ds,2-4*a13*h['log_std'].exp()*h['eps'],atol=1e-5,rtol=1e-5)
    # The zero-multiplier branches must agree after a real Adam step including its history.
    from copy import deepcopy
    def virtual(g):
        module=deepcopy(ag.model._pi)
        opt=torch.optim.Adam(module.parameters())
        opt.load_state_dict(deepcopy(ag.pi_optim.state_dict()))
        cur=0
        for p in module.parameters():
            p.grad=g[cur:cur+p.numel()].reshape_as(p).clone()
            cur+=p.numel()
        assert cur==len(g)
        torch.nn.utils.clip_grad_norm_(module.parameters(),ag.cfg.grad_clip_norm)
        opt.step()
        return torch.nn.utils.parameters_to_vector(module.parameters()).detach()
    torch.testing.assert_close(virtual(configs['D'][3]),virtual(configs['B'][3]),atol=1e-7,rtol=1e-6)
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
    return dict(max_abs_values=diff[0],max_abs_loss=diff[1],max_abs_weighted_risk_identity=float(err),
                risk_path=float((d-b).norm()),lambda_zero_max_abs=zero,
                P_M_isolated=True,immediate_cost_connected=True,actor_only=True,readout_isolated=True,
                shared_rng=True,zero_adam_equal=True,new_entropy_derivatives=True,diagnostics_rng_unchanged=True,H0_matches=True,test_lambda=.3)

def snapshot(ag):
    return {k:v.detach().cpu().clone() for k,v in ag.model.state_dict().items() if torch.is_tensor(v) and not v.is_meta}

def check_init(ag,env):
    m=ag.model
    for a,b in [(m._Qs,m._target_Qs),(m.task_values,m.target_task_values),(m.cost_values,m.target_cost_values)]:
        for k,v in a.params.items(True,True):
            assert torch.equal(v,b.params[k]) and v.data_ptr()!=b.params[k].data_ptr()
    assert not ag.optim.state and not ag.pi_optim.state
    init=snapshot(ag)
    diffs={}
    orig=base.rng_state()
    for seed in [1,2]:
        base.enforce_strict_fp32(seed,label='test')
        other,_,_=create_agent(env.envs[0],'B',seed=seed)
        chk=snapshot(other)
        for k in ('_encoder','_pi','_dynamics','_Qs','task_values','cost_values','cost_heads','_reward','_termination'):
            diffs[k]=sum(not torch.equal(chk[t],v) for t,v in init.items() if t.startswith(k+'.'))
        if seed==1:
            assert all(torch.equal(chk[t],v) for t,v in init.items()),diffs
        else:
            assert all(diffs.values()),diffs
        del other,chk
    base.restore_rng(orig)
    return init,diffs

def sample(ag,l,rep,env,col,k):
    active=env.active_mask.astype(bool)
    actions=np.zeros((env.size,env.cap,2),dtype='f')
    actions[active]=policy_actions(ag,env.actor_observations()[active],deterministic=False)
    step=env.step_all_agents(actions,np.ones(16,dtype=bool))
    world=10000+k+16
    col.observe_and_commit(env,actions,step,rep,None,world)
    l.pid.refresh(rep.pending,k+1)
    data=rep.sample_updates(16,world_step=world)
    ob=data['obs'][0].clone()
    batches=base.UpdateBatches(data,rep)
    l.logs=dict(m1=io.StringIO())
    for j in range(16):
        batch=(*batches.sample(),(data['initial_goal_distance'][j,:1,:,None]>=100).to(ag.device))
        stats,_=l.update(batch,k+j,outcome=rep.pop_outcome(world,16-j),compute_grad_diag=(j==15))
    flat=torch.cat([x.detach().flatten() for n in (ag.model,l.online.read) for x in n.parameters() if not x.is_meta])
    return actions,ob,flat,stats['pi_loss'].clone(),rep.total_rows,l.pid.readings.copy(),rep.mc.copy(),l.online.updates

def main():
    t=perf_counter()
    result=dict(events=events(),eligibility=short_checks())
    spec=route_spec('D1')
    base.enforce_strict_fp32(1,label='C_v13/short')
    ag,cfg,rep,env,col=restore()
    init,diffs=check_init(ag,env)
    warm,rd=warm_start(env,ag,col,rep,spec,None)
    assert all(torch.equal(init[k],v) for k,v in snapshot(ag).items())
    print('Init / warmup OK',warm)
    result.update(target_sync=True,empty_optimizers=True,same_seed_equal=True,changed_tensors_seed2=diffs,warmup=warm)
    l=Learner(ag,dict(b_P=B_P),spec,rd)
    sample(ag,l,rep,env,col,0)
    with TemporaryDirectory(dir=ROOT/'build/testing') as tmp:
        path=ROOT/'build'/tmp/'probe.pt'
        base.atomic_torch_save(dict(gradient_updates=16,calibration=dict(b_P=B_P),model=ag.model.state_dict(),
            scale=ag.scale.state_dict(),learner=l.state_dict(),optimizer=ag.optim.state_dict(),policy_optimizer=ag.pi_optim.state_dict(),
            readout=l.online.state_dict(),collector=col.save(),simulator=env.save(),replay=rep.save_state(),rng=base.rng_state()),path)
        before=sample(ag,l,rep,env,col,16)
        env.close()
        del ag,l,rep,env,col,rd,init
        state=torch.load(path,mmap=True,map_location='cpu',weights_only=False)
        ag,l,rep,env,col=restore(state)
        after=sample(ag,l,rep,env,col,16)
        env.close()
        assert np.array_equal(before[0],after[0]) and torch.equal(before[1],after[1]) and before[4:]==after[4:]
        for i in (2,3):
            torch.testing.assert_close(before[i],after[i],atol=1e-6,rtol=1e-6)
        result.update(resume_action_and_batch_match=True,resume_max_abs_weights=float((before[2]-after[2]).abs().max()),
            resume_max_abs_loss=float((before[3]-after[3]).abs()),b_P=l.pid.scale,capacity=rep.capacity)
        batch=rep._prepare_batch(rep.sample_updates(1)[0])
        result.update(paired(ag,l,batch))
    result.update(seconds=perf_counter()-t,disposable_updates=48,zero_adam_copies=2,formal_updates=0)
    print(result)
    base.atomic_write_json(ROOT/'reports/short_test.json',result)

if __name__=='__main__':
    main()
