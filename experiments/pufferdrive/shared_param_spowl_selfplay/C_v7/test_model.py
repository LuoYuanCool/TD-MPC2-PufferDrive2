"""Boundary checks with temporary initial models, no optimizer updates."""
import json
import torch
from cv7_model import (ROOT, cv4, create_agent, task_scores, task_target, shift, decode,
                       MonitorOnly, outcome_loss, task_error)
from test_replay import test_replay

def main():
    test_replay()
    base=cv4.base
    layout=json.loads((ROOT.parent/'C_v6/Global/configs/resolved.json').read_text())['native_layout']
    base.enforce_strict_fp32(1,label="C_v7 short test")
    report={}
    for group in ('D','C'):
        ag,cfg,_=create_agent(layout,group,compile_flag=False)
        obs=torch.zeros(6,1126,device=ag.device)
        obs[:,-5:]=1.
        obs[:,-2]=obs.new_tensor([90,90,1,1,1,1])/90
        z=ag.model.encode(obs,None).detach()
        a,_=ag.model.pi(z,None)
        sg,ps,p=task_scores(ag,z,a)
        gr=torch.autograd.grad(sg.mean(),ag.model._pi.parameters())
        g=torch.stack([x.norm() for x in gr]).norm().item()
        assert 0 < g < float('inf')
        packed=obs.new_zeros((6,9))
        packed[:,5]=1
        packed[[0,2,3],0]=1
        packed[2:,3]=1
        packed[3,7]=1
        packed[4,7]=2
        nxt=z.clone()
        nxt[:,-1]=(nxt[:,-1]-1/90).clamp_min(0)
        y=task_target(ag,nxt,a.detach(),packed)
        if group=='D':
            assert (p[2:,1:90]==0).all() and torch.allclose(p.sum(-1),torch.ones_like(ps[:,0]))
            assert y.argmax(-1)[[0,2,3,4,5]].tolist()==[0,0,90,91,92]
            assert y[1,0]==0 and torch.allclose(y.sum(-1),torch.ones_like(ps[:,0]))
            dist=torch.zeros_like(p)
            dist[0,88]=1
            assert shift(dist)[0,89]==1
            nxt_score=task_scores(ag,nxt,a.detach())[0]
            assert torch.allclose((y[1,:90]*ag.goal_weights).sum(),ag.gamma_goal*nxt_score[1])
        else:
            assert y[[0,2,3,4,5],0].tolist()==[1,1,0,0,0]
        e=task_error(ag,z,a.detach(),y)
        loss=outcome_loss(ag,(obs,a.detach(),torch.tensor([0,89,0,90,91,92]),obs.new_full((6,),1/6)))
        assert e.isfinite().all() and loss.isfinite()
        report[group]=dict(gradient_to_actor=g,outcome=float(loss.detach()),td=float(e.mean().detach()))
    ctl=MonitorOnly()
    ctl.calibrate(.1)
    info=ctl.step(100.,199999)
    assert info['lambda_pid']>0 and info['lam_k']==info['lambda_eff']==0
    x=torch.tensor(1.,requires_grad=True)
    assert torch.autograd.grad((x+info['lam_k']*x**2)/(1+info['lam_k']),x)[0]==1
    report.update(S=info, replay="pass",boundaries="pass",optimizer_updates=0)
    base.atomic_write_json(ROOT/'reports/short_test.json',report)
    print(report,flush=True)

if __name__=='__main__':
    main()
