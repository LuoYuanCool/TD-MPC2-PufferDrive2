"""CPU target and replay tests. The isolated GPU check never trains a policy."""
import argparse
from types import SimpleNamespace
from time import perf_counter
import json
import torch
from torch import nn
from tensordict import TensorDict

from pilot_model import ROOT, B_P, cv4, Replay, VehicleEnv, create_agent, Learner, vec, integrate
from train import route_spec
from readout import aligned_targets, DplusReadout, joint_losses
from C_v11.readout import Readouts, _state
from cv12_replay import short_checks
base=cv4.base


class ProbeDynamics(nn.Module):
    def __init__(self):
        super().__init__()
        self.s = nn.Parameter(torch.tensor(1.))

    def encode(self, obs, task):
        return obs[..., :1] * self.s

    def next(self,z,a,task):
        return z + (a[...,:1]+1.)*self.s


def readout_state(size, device, n_updates=100000):
    read = Readouts(size, 0., 1.).to(device)
    opt = torch.optim.Adam(read.parameters(),lr=.001)
    return _state(read,opt,{},n_updates)


def test_targets():
    # Five columns: no prior history, depth one, depth two with a terminal,
    # an interior gap, and a last valid action followed by padding.
    model=ProbeDynamics()
    z=torch.tensor([10.,15.,20.,25.])[:,None,None].repeat(1,5,1).requires_grad_()
    a=torch.tensor([.3,.4,.5])[:,None,None].repeat(1,5,2).requires_grad_()
    packed=torch.zeros(3,5,9)
    packed[0,0,7]=1
    packed[2,0,0]=1
    packed[1,2,0]=1
    packed[1,2,7]=2
    packed[0,4,3]=1
    packed[0,4,1]=1
    packed[1:,4]=float('nan')
    packed[...,4]=.25
    hobs=torch.tensor([[1.],[3.]])[:,None,:].repeat(1,5,1).requires_grad_()
    ha=torch.tensor([[.1],[.2]])[:,None,:].repeat(1,5,2).requires_grad_()
    ok=torch.tensor([[0,0,1,1,1],[0,1,1,1,1]],dtype=torch.bool)
    contiguous=torch.ones(3,5,dtype=torch.bool)
    contiguous[1,3]=False
    history=(hobs,ha,ok,contiguous)
    rew=torch.ones(3,5,1)
    x,y,event,valid,w=aligned_targets(model,z,a,packed,rew,history)
    ok_rows=torch.tensor([[1,1,1,1,1],[1,1,1,0,0],[1,1,0,0,0]],dtype=torch.bool)
    assert torch.equal(valid,ok_rows)
    assert torch.equal(w.sum(0),valid.float())
    assert w[:,0,0].tolist()==[1,0,0] and w[:,0,1].tolist()==[.5,.5,0]
    assert w[:,0,2].tolist()==[.5,.25,.25]
    assert w[:,1,0].tolist()==[.5,.5,0] and w[:,2,0].tolist()==[.5,.25,.25]
    assert event[:,0].tolist()==[2,0,1] and event[1,2]==3
    assert torch.equal(y[valid],torch.full_like(y[valid],.75))
    torch.testing.assert_close(x[:,0,2,0],torch.tensor([10.,4.2,3.3]))
    torch.testing.assert_close(x[:,1,2,0],torch.tensor([15.,11.3,5.5]))
    torch.testing.assert_close(x[:,2,0,0],torch.tensor([20.,16.4,12.7]))
    torch.testing.assert_close(x[...,1:][w>0], a.expand(3,-1,-1,-1)[w>0])
    assert not x.requires_grad and torch.isfinite(x).all()
    online=DplusReadout(readout_state(3,'cpu'),'cpu',model)
    with torch.no_grad():
        expected=0.
        for t,b in torch.nonzero(valid):
            losses=[-online.read.joint(x[k,t,b]).log_softmax(0)[event[t,b]] for k in range(3) if w[k,t,b]>0]
            expected+=losses[0] if len(losses)==1 else .5*(losses[0]+torch.stack(losses[1:]).mean())
        expected/=valid.sum()
        real_mse,_=online.read.losses(x[0].flatten(0,1), y.flatten(), event.flatten(),valid.flatten())
    online.history=history
    out=online.update(z,a,packed,rew)
    assert online.history is None
    torch.testing.assert_close(out['rd_ce'],expected)
    torch.testing.assert_close(out['rd_mse'],real_mse)
    assert all(t.grad is None for t in (z,a,hobs,ha,model.s))
    assert all(not t.requires_grad and t.grad is None for t in online.read.parameters())
    assert online.updates==100001 and all(int(s['step'])==1 for s in online.opt.state.values())
    return dict(n=int(valid.sum()), ce=float(expected), mse=float(real_mse),
                weights_per_target=w.sum(0)[valid].tolist(),no_trunk_grad=True,
                terminal_included=True,masked_padding=True,gap_rejected=True,
                outgoing_action_and_event=True,optimizer_steps=1)


def test_replay():
    cfg=SimpleNamespace(seed=1,horizon=3,buffer_size=32,steps=32,batch_size=16,multitask=False,drive_envs=16)
    rep=Replay(cfg,12,90,'fixed_length',device='cpu')
    for uid,n in enumerate([6,8,7,6,9,10,8]):
        t=torch.arange(n)
        term=torch.zeros(n)
        term[0],term[-1]=float('nan'),1.
        obs=torch.zeros(n,7)
        obs[:,0]=uid*100+t
        action=torch.stack((t.float()/10, -t.float()/10),-1)
        action[0]=float('nan')
        td=TensorDict(dict(obs=obs,condition=torch.ones(n,3),map_id=torch.ones(n).long()*uid,
            reward=torch.zeros(n),action=action,r_goal=torch.zeros(n),m_i=torch.ones(n),terminated=term,
            truncated=torch.zeros(n).bool(),time_limit=torch.zeros(n).bool(),
            collection_world_step=16*t+160*uid,
            task_clock=torch.stack([1.-t/90.,torch.ones(n)],-1),event=(t==2).long()),batch_size=(n,))
        rep.add(td)
    initial=rep.save_state()
    regular=Replay(cfg,12,90,'fixed_length',device='cpu')
    regular.restore(initial)
    sample,side=rep.sample_with_history(4,1200)
    baseline=regular.sample_updates(4,1200)
    for k in sample.keys():
        torch.testing.assert_close(baseline[k],sample[k],rtol=0.,atol=0.,equal_nan=True)
    assert regular.rng.bit_generator.state==rep.rng.bit_generator.state
    t=sample['obs'][:,0,:,0]
    p,a,mask,continuity=side
    assert continuity.all() and torch.isfinite(a).all()
    # Absolute window starts >= total_rows-capacity, including a partially evicted life.
    floor=rep.total_rows-rep.capacity
    for depth in (1,2):
        possible=((t%100)>=depth) & ((t%100+torch.tensor([0,6,14,21,27,36,46])[(t//100).long()])>=floor+depth)
        assert torch.equal(possible,mask[:,-depth])
        assert torch.equal(p[:,-depth,:,0][possible],t[possible]-depth)
        torch.testing.assert_close(a[:,-depth,:,0][possible],(t[possible]%100-depth+1)/10)
    incoming=sample['action'][0,1:]
    obs,act,rew,packed,_=rep._prepare_batch(sample[0])
    assert torch.equal(incoming,act)
    assert torch.equal(packed[...,7],sample['native_event'][0,1:])
    return dict(windows=t.numel(),same_windows_and_rng=True,oldest_row=floor,
                usable_histories=mask.sum((0,2)).tolist(),packed_no_second_shift=True)


def events():
    kinds=torch.tensor([[1,2,3,0,0],[0,0,0,0,0],[0,1,0,0,0]])
    probs=torch.nn.functional.one_hot(kinds,4).float()
    left=torch.tensor([8,8,1,1,8])[:,None]
    one=torch.ones_like(left).float()
    steps=[(one,p,left>i+1) for i,p in enumerate(probs)]
    got=torch.cat(integrate(steps,left>0,one,lambda:(2*one,.8*one,.25*one)),1)
    total=1+.95+.95**2
    torch.testing.assert_close(got,torch.tensor([[1,1,0],[total,0,1],[1,0,1],[1,0,0],
                                                [total+2*.95**3,.99**3*.8,.25]]))
    return got.tolist()


def paired(ag,learner,batch):
    obs,act,rew,pk,_=batch
    z=ag.model.encode(obs,None)
    risk=ag.predictions(z[:-1],act,'cost_values')
    assert torch.autograd.grad(risk.mean(),z,allow_unused=True)[0] is None
    # V12 initializes the last immediate-cost projection at exactly zero.
    # On a zero-update model a connected derivative can therefore be zero.
    immediate=torch.autograd.grad(ag.predictions(z[:-1],act,'cost_heads').mean(),z)[0]
    assert torch.isfinite(immediate).all()
    if int(ag.model.actor_update_count)>0:
        assert immediate.norm()>0
    ag.model.train()
    ag.model.target_task_values.eval()
    ag.model.target_cost_values.eval()
    params=learner.pi_params
    state=base.rng_state()
    old=learner.which
    def single(group):
        base.restore_rng(state)
        spec=route_spec(group)
        learner.which=spec['reward_bptt'],spec['risk_bptt']
        (r,p),_,v,_,_=learner.objectives(z,pk,update_scale=False)
        loss=(r+.3*(p-learner.pid.readings['d_k']))/1.3
        model_params=[t for t in ag.model.parameters()
                      if not t.is_meta and t.requires_grad and id(t) not in set(map(id,params))]
        hidden=torch.autograd.grad(loss,model_params,retain_graph=True,allow_unused=True)
        assert all(t is None for t in hidden)
        assert all(not t.requires_grad for t in learner.online.read.parameters())
        return torch.cat(v,-1).detach(),loss.detach(),vec(loss,params),vec(r,params),vec(p,params),torch.cuda.get_rng_state()
    b,d=single('B'),single('D')
    diff=[float((b[i]-d[i]).abs().max()) for i in (0,1,3)]
    inc=(d[4]-b[4])*(.3/1.3)
    err=float((d[2]-b[2]-inc).abs().max())
    assert err<1e-5 and max(diff)<1e-6
    assert torch.equal(b[5],d[5])
    for row in (b,d):
        torch.testing.assert_close(row[2],(row[3]+.3*row[4])/1.3,atol=1e-6,rtol=1e-5)
    assert all(t.grad is None for t in ag.model.parameters())
    assert all(t.grad is None for t in learner.online.read.parameters())
    learner.which=old
    ag.model.eval()
    base.restore_rng(state)
    return dict(max_value_abs=diff[0],max_loss_abs=diff[1],zero_lambda_gradient_max_abs=diff[2],
                nonzero_lambda=.3,weighted_risk_increment_norm=float(inc.norm()),
                weighted_risk_identity_max_abs=err,shared_rng=True,V10I=True,actor_only_grad=True,immediate_connected=True,
                immediate_grad_norm=float(immediate.norm()))


def gpu_check():
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    spec=route_spec('Dplus')
    cfg0,_=cv4.load_spowl_cfg_and_safety(lr=spec['learning_rate'],compile_flag=False,seed=1)
    env=VehicleEnv(cfg0.drive_map_dir,16,1,cfg0.drive_workers,evaluation=False,route='Global')
    try:
        ag,cfg,_=create_agent(env.envs[0],'D',compile_flag=False)
        native=env.actor_observations()[env.active_mask.astype(bool)]
        assert native.shape[1]==1126
        obs=torch.as_tensor(native[:32],device=ag.device).repeat(4,1,1)
        act=obs.new_zeros(3,obs.shape[1],2)
        packed=obs.new_zeros(3,obs.shape[1],9)
        packed[...,[5,6,8]]=1
        packed[-1,:2,0]=1
        packed[-1,1:3,7]=1
        rew=obs.new_zeros(3,obs.shape[1],1)
        z=ag.model.encode(obs,None)
        state=readout_state(z.shape[-1]+2,ag.device)
        rd=DplusReadout(state,ag.device,ag.model)
        learner=Learner(ag,dict(b_P=B_P),spec,rd)
        assert not ag.optim.state and not ag.pi_optim.state
        stats=paired(ag,learner,(obs,act,rew,packed,None))
        good=torch.ones_like(act[...,0]).bool()
        rd.history=(obs[:2],act[:2],good[:2],good)
        out=rd.update(z,act,packed,rew)
        assert all(torch.isfinite(t).all() for t in out.values())
        assert all(t.grad is None for t in ag.model.parameters())
        assert all(p.grad is None and not p.requires_grad for p in rd.read.parameters())
        return dict(**stats,readout={k:float(v) for k,v in out.items()},
                    native_obs=len(native),train_updates=0,readout_probe_updates=1)
    finally:
        env.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--cpu',action='store_true')
    mode.add_argument('--gpu',action='store_true')
    args=parser.parse_args()
    label='cpu' if args.cpu else 'gpu'
    t0=perf_counter()
    if args.cpu:
        assert not torch.cuda.is_available()
    base.enforce_strict_fp32(1,label=f'pilot_test/{label}')
    if args.cpu:
        checks=dict(targets=test_targets(),history=test_replay(),eligibility=short_checks(),integration=events())
    else:
        checks=gpu_check()
    checks.update(seconds=perf_counter()-t0)
    checks['pass']=True
    base.atomic_write_json(ROOT/'reports'/f'test_{label}.json',checks)
    print(json.dumps(checks,ensure_ascii=False))
