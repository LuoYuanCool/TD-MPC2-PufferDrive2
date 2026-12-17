"""Exercise the real C_v13 actor objective with a CPU copy of the offline D1 probe."""
from train import route_spec, Learner
from learner import gradient_metrics, masked_mean, vec
from entropy13 import actor_start, squashed, measure
from base import network,tail,torch
import m2
from pathlib import Path
from types import SimpleNamespace as NS
import json,time,os,copy,math
ROOT=Path(__file__).resolve().parent

def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and torch.get_num_threads()==2
    timer=time.monotonic()
    torch.random.default_generator.manual_seed(1213)
    mu=torch.tensor([[-1e4,1e4],[0.,.3],[30.,-23.]],requires_grad=True)
    ls=torch.tensor([[-10.,2.],[.1,1.],[2.,-4.]],requires_grad=True)
    eps=torch.randn_like(ls)
    a,h,u=squashed(mu,ls,eps)
    dm,ds=torch.autograd.grad(h.sum(),(mu,ls))
    torch.testing.assert_close(dm,-4*a)
    torch.testing.assert_close(ds,2-4*a*ls.exp()*eps)
    assert all(torch.isfinite(x).all() for x in (a,h,dm,ds))
    ag,rd,s=m2._load('D1',300000)
    spec=route_spec('D1')
    assert ag.cfg.entropy_coef==s['runtime']['algorithm']['entropy_coef']==1e-4
    assert spec['design']['B']['risk_bptt']==False and spec['design']['D']['risk_bptt']
    idx=m2._indices(s['replay'])[0]
    z,v,c,amp,_=tail._starts(ag,s['replay'],idx,False)
    z=z.view(4,256,-1)
    f=s['replay']['fields']
    rows=torch.tensor(idx[1:]%s['replay']['capacity'])
    pk=torch.zeros(3,256,9)
    for j,k in [(0,'terminated'),(3,'time_limit')]:pk[...,j]=f[k][rows].float()
    pk[...,5]=c[:-1]; pk[...,8]=c[1:]; pk[...,6]=amp[:-1]
    params=tuple(ag.model._pi.requires_grad_(True).parameters())
    l=NS(agent=ag,pid=NS(scale=spec['safety']['b_P'] if 'b_P' in spec['safety'] else 154/2048),
         online=NS(read=rd),_rho_pi=ag.cfg.rho**torch.arange(4))
    assert l.pid.scale==154/2048
    rng=torch.get_rng_state()
    old,old_info=ag.model.pi(z,None)
    after_old=torch.get_rng_state()
    torch.set_rng_state(rng)
    a,info=actor_start(ag.model,z)
    assert torch.equal(a,old) and torch.equal(after_old,torch.get_rng_state())
    torch.set_rng_state(rng)
    a,info=actor_start(ag.model,z.flatten(0,1))
    p={'root':(info['mu'],info['log_std']),'u':[info['u']],'a':[a]}
    ent={}
    g=m2._entropy(ag,p,info['eps'],torch.ones(a.shape[:-1]),params,torch.ones(a.shape[:-1],dtype=torch.bool),ent)
    # M2 concatenates the per-axis terms with a scalar sample at column 6.
    assert (info['scaled_entropy'].detach().numpy().squeeze(-1)==ent['squashed'][...,6]).all()
    torch.testing.assert_close(g['squashed'],vec(info['scaled_entropy'].sum(),params)*ag.cfg.entropy_coef)
    out=dict(extreme_finite=True,action_equal=True,u3_equal=True,d=2,derivative_error=float((dm+4*(mu.detach()+ls.detach().exp()*eps).tanh()).abs().max()))
    def path(branch,both=False):
        torch.set_rng_state(rng)
        l.which=True,branch=='D'
        (r,p),pairs,values,local,_=Learner.objectives(l,z,pk,both=both,update_scale=False)
        valid,act,inf,*_=local
        assert torch.equal(valid.squeeze(-1),v) and torch.equal(act,old)
        stream=torch.get_rng_state()
        if both:
            report=gradient_metrics(pairs,l.which,params,.3)
            report.update(measure(inf,act,values[2],valid&c.unsqueeze(-1),valid,params,r,.3,l._rho_pi,ag.cfg.entropy_coef,masked_mean,vec))
            assert all(math.isfinite(x) for x in report.values() if x is not None)
            assert not any(p.grad is not None for p in params)
            out['diagnostic_keys']=len(report)
        assert torch.equal(stream,torch.get_rng_state())
        return torch.cat(values,-1).detach(),vec(r,params),vec(p,params),vec((r+.3*p)/1.3,params),stream
    b=path('B'); d=path('D')
    for branch,reference in [('B',b),('D',d)]:
        for x,y in zip(path(branch,True),reference):torch.testing.assert_close(x,y)
    for j in (0,1,4):assert torch.equal(b[j],d[j])
    err=(d[3]-b[3]-.3/1.3*(d[2]-b[2])).abs().max()
    assert err<1e-6 and (d[3]-b[3]).norm()>0
    def adam(x):
        layer=copy.deepcopy(ag.model._pi)
        op=torch.optim.Adam(layer.parameters())
        state=copy.deepcopy(s['policy_optimizer'])
        state['param_groups'][0].update(capturable=False,foreach=False,fused=False)
        op.load_state_dict(state)
        q=0
        for w in layer.parameters():
            w.grad=x[q:q+w.numel()].reshape_as(w).clone();q+=w.numel()
        torch.nn.utils.clip_grad_norm_(layer.parameters(),20)
        op.step()
        return torch.nn.utils.parameters_to_vector(layer.parameters()).detach()
    assert torch.equal(adam(b[1]),adam(d[1]))
    out.update(test_only='C_v12 D1 300K M2 first batch, CPU',batch=256,formal_updates=0,
        zero_step_equal=True,bd_stream_equal=True,bd_value_equal=True,nonzero_grad_error=float(err),
        elapsed=time.monotonic()-timer)
    tmp=ROOT/'reports/cpu_pass.tmp'
    tmp.write_text(json.dumps(out,indent=2));tmp.replace(ROOT/'reports/cpu_pass.json')
    print(out)
if __name__=='__main__':main()
