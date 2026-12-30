"""Counterfactual Adam on detached parameter copies. Never steps a live optimizer."""
import torch

def flat(a):return torch.cat([v.detach().reshape(-1) for v in a])
def cos(a,b):return float(torch.nn.functional.cosine_similarity(flat(a),flat(b),dim=0))
class Shadow:
    def __init__(self,optim,params):
        self.optim=optim;self.params=params
        active=set(params);groups=[g for g in optim.param_groups if any(p in active for p in g['params'])]
        assert len(groups)==1 and type(optim)==torch.optim.Adam
        g=groups[0]
        assert not g['amsgrad'] and not g['weight_decay'] and not g['maximize']
        self.g=g
        self.p=[p.detach().clone() for p in params]
        self.state=[{k:v.detach().clone() for k,v in optim.state.get(p,{}).items()} for p in params]
    @torch.no_grad()
    def calc(self,grads):
        # Same Adam foreach/single dispatch, dtype, capturable steps, epsilon and bias corrections.
        g=self.g
        a=[t.clone() for t in self.p]
        def buf(k):
            return [s[k].clone() if s else (p.new_zeros(()) if k=='step' else torch.zeros_like(p)) for p,s in zip(a,self.state)]
        m,v,step=buf('exp_avg'),buf('exp_avg_sq'),buf('step')
        torch.optim._functional.adam(a,list(grads),m,v,[],step,beta1=g['betas'][0],beta2=g['betas'][1],
            **{key:g[key] for key in ['amsgrad','lr','weight_decay','eps','maximize','capturable','foreach','fused']})
        return a,m,v
    @torch.no_grad()
    def measure(self,full,off,k,allow_noop=False):
        a,m,v=self.calc(full)
        b,_,_=self.calc(off)
        now=flat(self.params);ref=flat(b)
        impact=float((now-ref).norm());noise=float((now-flat(a)).norm())
        states=[self.optim.state[p] for p in self.params]
        assert all(int(s['step'])==k for s in states)
        assert all(torch.equal(s['exp_avg'],x) and torch.equal(s['exp_avg_sq'],y) for s,x,y in zip(states,m,v))
        assert noise<=1e-6 and impact>=0,(k,noise,impact)
        if impact<=max(5*noise,1e-9):
            assert allow_noop and noise==0.,(k,noise,impact)
            impact=0.
        return impact,noise,float((now-flat(self.p)).norm())

def checked(v):
    assert torch.isfinite(v) and v>0,v
    return float(v)
