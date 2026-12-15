"""Paired single-step Adam counterfactuals and common-state deployment queries."""
from copy import deepcopy
import numpy as np
import torch
from torch import nn
from cv10_model import ROOT,task_scores,safety_members,vec,cv4
base=cv4.base
flat=nn.utils.parameters_to_vector

def alignment(a,b,key):
    dot=a@b
    cosine=dot/(a.norm()*b.norm()).clamp_min(1e-30)
    return {f'cos_{key}':float(cosine), f'I_{key}':float((-dot).clamp_min(0)/b.norm().clamp_min(1e-30))}

def holdout(ag):
    with np.load(ROOT/'artifacts/shared/evaluations/250000/first_life.npz') as f:
        ix=np.random.default_rng(10010).choice(np.flatnonzero(f['clean_before']),4096,replace=False)
        def get(k):return torch.as_tensor(f[k][ix],device=ag.device,dtype=torch.float32)
        dist=get('start_goal_distance')[:,None]
        return get('obs'),dist>=100,1.5*((dist-2)/8).clamp(0,1)

def decisions(ag,net,z,long,amplitude,b):
    a=net(z).chunk(2,-1)[0].tanh()
    sg=task_scores(ag,z,a)[0]
    p=safety_members(ag,z,a,detach=True)[0].mean(0)
    t=-ag.scale(amplitude*sg)
    return a,dict(TL=t[long].double().mean(),TS=t[~long].double().mean(),
                  CS=(p[~long]/b).double().mean(),CL=(p[long]/b).double().mean())

def marginal(learner,step,loss,obj,pr,held):
    ag=learner.agent
    params=learner.pi_params
    l=learner._lam_buf.detach()
    u1=loss-l/(1+l)*obj['CS']
    u2=loss+pr['w']*obj['TL']
    u3=loss+l/(1+l)*(pr['scale']-1)*obj['CS']
    replicas={}
    for name,L in zip(('U1','U2','U3'),(u1,u2,u3)):
        net,opt=deepcopy((ag.model._pi,ag.pi_optim))
        ps=[p for group in opt.param_groups for p in group['params']]
        assert set(ps)==set(net.parameters())
        for p,g in zip(ps,torch.autograd.grad(L,params,retain_graph=True)):
            p.grad=g.detach().clone()
        nn.utils.clip_grad_norm_(ps,ag.cfg.grad_clip_norm)
        opt.step()
        replicas[name]=net
    if step in (260000,280000,300000):
        base.atomic_torch_save({n:m.state_dict() for n,m in replicas.items()}, ROOT/f'artifacts/m2/{step}.pt')
    obs,long,amp=held
    z=ag.model.encode(obs,None).detach()
    a0,pre=decisions(ag,ag.model._pi,z,long,amp,learner.pid.scale)
    a0=a0.detach()
    h=vec(pre['TL'],params)
    before=flat(params).detach()
    @torch.no_grad()
    def finish(diag):
        nets=dict(U0=ag.model._pi,**replicas)
        vals={}
        for name,net in nets.items():
            a,d=decisions(ag,net,z,long,amp,learner.pid.scale)
            da=a-a0
            d.update(param_l2=(flat(net.parameters())-before).norm(),
                     accel=da[:,0].mean(),steer=da[:,1].mean(),
                     accel_abs=da[:,0].abs().mean(),steer_abs=da[:,1].abs().mean(),
                     long_accel=da[long.squeeze(),0].mean(),short_accel=da[~long.squeeze(),0].mean())
            vals[name]={key:float(v) for key,v in d.items()}
        delta=flat(params)-flat(replicas['U1'].parameters())
        u=vals['U0']
        harm=u['TL']-vals['U1']['TL']
        base.write_jsonl(learner.logs['m2'],dict(step=step,**vals,
            harm=harm,actual=harm,pred=float(h.double()@delta.double()),marginal=float(delta.norm()),
            gain=u['TL']-vals['U2']['TL'],risk=vals['U2']['CS']-u['CS'],
            shrink_gain=u['TL']-vals['U3']['TL'],cos=diag['cos_SL'],I=diag['I_SL'],cs=diag['g_CS']))
    return finish
