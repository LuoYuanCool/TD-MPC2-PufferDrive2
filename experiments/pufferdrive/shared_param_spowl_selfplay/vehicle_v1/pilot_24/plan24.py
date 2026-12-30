"""Pilot24 single-state plan. All training overrides are local to this process."""
import os,torch,hashlib,json,numpy as np
from pathlib import Path
from types import MethodType
from pilot24_readout import Pilot24Plan,transport,log_density
ROOT=Path(__file__).resolve().parent
SEED=20261224
RUN='P24C-20261224-seed1'
def newplan(device='cpu'):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(SEED+1)
        net=Pilot24Plan()
    assert sum(v.numel() for v in net.parameters())==169336
    return net.to(device)
def axis_params(net,j):
    return [p for m in (net.p[j],net.g[j],net.read[j]) for p in m.parameters()]
def policy_state(st,planned):
    z={k:v.detach().cpu() for k,v in st.items() if k.startswith(('_encoder.','_pi.','_plan.'))}
    assert any(k.startswith('_plan.') for k in z)==planned
    assert '_pi.2.weight' in z and any(k.startswith('_encoder.') for k in z)
    if planned:
        assert len([k for k in z if k.startswith('_plan.')])==18
        assert all('_plan.read.%s.weight'%j in z for j in range(2))
    return z
def digest(st):
    h=hashlib.sha256()
    for n in sorted(st):h.update(np.ascontiguousarray(st[n].detach().cpu().numpy()).tobytes())
    return h.hexdigest()
def det(model,z):
    return transport(model._pi(z)[...,:2].tanh(),model._plan(z)[0])
def suffix(model,z,noise):
    mu,raw=model._pi(z).chunk(2,-1)
    std=(model.log_std_min+.5*model.log_std_dif*(raw.tanh()+1)).exp()
    return transport((mu+noise*std).tanh(),model._plan(z)[0])
def pi24(self,z,task):
    from common import math
    from tensordict import TensorDict
    assert not self.cfg.multitask and task is None
    mu,raw=self._pi(z).chunk(2,-1)
    ls=math.log_std(raw,self.log_std_min,self.log_std_dif)
    noise=torch.randn_like(mu)
    lp=math.gaussian_logprob(noise,ls)
    scale=lp*noise.shape[-1]
    mu,sample,lp=math.squash(mu,mu+noise*ls.exp(),lp)
    d=self._plan(z)[0]
    lp=log_density(lp,d)
    return transport(sample,d),TensorDict(dict(mean=transport(mu,d),log_std=ls,action_prob=1.,entropy=-lp,scaled_entropy=-lp*(scale/(lp+1.e-8))))
def attach(agent):
    import C_v11.imagination as im
    m=agent.model
    assert not hasattr(m,'_plan')
    m._plan=newplan(agent.device)
    m.pi=MethodType(pi24,m)
    im.sampled_action=suffix
    # Keep the original Adam group, the old prefix order and all its hyperparameters.
    opt=agent.pi_optim
    assert len(opt.param_groups)==1
    g=opt.param_groups[0];assert [id(v) for v in g['params']]==[id(v) for v in m._pi.parameters()]
    g['params'].extend(m._plan.parameters())
    assert len(set(g['params']))==len(g['params'])
def names(ag):
    look={id(p):k for k,p in ag.model.named_parameters()}
    return {k:[[look[id(p)] for p in g['params']] for g in o.param_groups] for k,o in [('model',ag.optim),('actor',ag.pi_optim)]}
def restore(ag,spec,saved,restore_fn):
    from train_optim import check_equal
    isparent=saved['gradient_updates']==100000
    before=names(ag)
    if not isparent:
        assert saved['run_id']==RUN and saved['arm24']=='P24C'
        attach(ag);assert names(ag)==saved['param_names']
    ln=restore_fn(ag,spec,saved)
    check_equal(saved['model'],ag.model.state_dict(),'restored networks')
    for k,opt in [('optimizer',ag.optim),('policy_optimizer',ag.pi_optim)]:
        check_equal(saved[k],opt.state_dict(),k)
    if isparent:
        attach(ag)
        assert names(ag)['actor'][0][:len(before['actor'][0])]==before['actor'][0]
        assert not any(p in ag.pi_optim.state for p in ag.model._plan.parameters())
    ln.pi_params=tuple(p for g in ag.pi_optim.param_groups for p in g['params'])
    assert len(ln.pi_params)==28 and ln.which==(True,True)
    assert {id(p) for p in ln.pi_params}.isdisjoint({id(v) for g in ag.optim.param_groups for v in g['params']})
    return ln
def install_cpu(s,st,planned):
    st=policy_state(st,planned)
    if not hasattr(s,'oldpi24'):s.oldpi24=s.pi
    env=s.environment([s.roster[min(s.train)]],s.TROOT)
    try:s.install(st,env.envs[0])
    finally:env.close()
    if planned:
        plan=newplan();plan.load_state_dict({k[6:]:v for k,v in st.items() if k.startswith('_plan.')})
        plan.eval().requires_grad_(False);s.m.update({k:v for k,v in st.items() if k.startswith('_plan.')})
        def forward(z,w):
            assert w is s.m
            return transport(s.oldpi24(z,w),plan(z)[0])
        s.pi=forward;s.plan=plan
    else:s.pi=s.oldpi24
    assert digest(s.m)==digest(st)
    return s.m
