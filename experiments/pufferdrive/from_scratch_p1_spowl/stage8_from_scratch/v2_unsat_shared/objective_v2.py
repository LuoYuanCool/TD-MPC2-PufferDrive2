"""Preserve the native policy sampler and add the masked mean-boundary loss."""
from contextlib import contextmanager
from types import FunctionType, MethodType
import torch
from torch.nn.functional import softplus

from common_v2 import assets
from common.world_model import WorldModel
from objective05 import Objective, absorb


class SquashTap:
    def __init__(self,native_math):
        self.native_math=native_math
        self.raw=None

    def __getattr__(self,key):
        return getattr(self.native_math,key)

    def squash(self,mean,a,log_prob):
        self.raw=(mean,a)
        return self.native_math.squash(mean,a,log_prob)


def install_policy(model, bounded=True):
    """Expose inputs to the original squash call without duplicating pi math."""
    if not hasattr(model,"_v2_pi_exposure"):
        original=WorldModel.pi
        scope=dict(original.__globals__)
        math_tap=SquashTap(scope["math"])
        scope["math"]=math_tap
        instrumented=FunctionType(original.__code__,scope,original.__name__,original.__defaults__,original.__closure__)

        def pi(self,z,task):
            action,info=instrumented(self,z,task)
            mean,u=math_tap.raw
            math_tap.raw=None
            info["mu_raw"]=mean
            info["u_raw"]=u
            return action,info

        model.pi=MethodType(pi,model)
        model._v2_pi_exposure=True
    if bounded and not hasattr(model,"_v2_bounds_installed"):
        model.log_std_min=model.log_std_min.to(dtype=torch.float32)
        model.log_std_dif=model.log_std_dif.to(dtype=torch.float32)
        def restore_bounds(module,_):
            apply_bounds(module)
        model.register_load_state_dict_post_hook(restore_bounds)
        model._v2_bounds_installed=True
    if bounded:
        apply_bounds(model)


@torch.no_grad()
def apply_bounds(model):
    model.log_std_min.fill_(-5.)
    model.log_std_dif.fill_(4.5)
    check_bounds(model)


def check_bounds(model):
    assert float(model.log_std_min)==-5. and float(model.log_std_dif)==4.5


def assert_sample(action,info):
    torch.testing.assert_close(info["u_raw"].tanh(),action,atol=0,rtol=0)
    torch.testing.assert_close(info["mu_raw"].tanh(),info["mean"],atol=0,rtol=0)


@contextmanager
def mean_probe(model,magnitude):
    if magnitude is None:
        yield
        return

    def perturb(_,args,output):
        raw,log=output.chunk(2,-1)
        sign=torch.where(raw.detach()<0,-1.,1.)
        # The detached offset changes the operating point while preserving
        # d(mu_perturbed)/d(mu_raw) = 1 for every Actor parameter.
        bias=(magnitude*sign - raw.detach())
        return torch.cat((raw+bias,log),-1)

    h=model._pi.register_forward_hook(perturb)
    try:
        yield
    finally:
        h.remove()


def sat(mu):
    return softplus(torch.sqrt(mu.square()+1e-8)-2.2,beta=5.).square().sum(-1)


class ObjectiveV2(Objective):
    def rollout_v2(self, data, h, detached, *, verify=False):
        x,hist,has,previous,has_prev,first=data
        if first is None or first.dtype!=torch.bool or first.shape!=x.shape[:-1]:
            raise ValueError("V2 Actor requires native first_lifecycle metadata")
        past,eff,mover=self.P1_initial(x,hist,has,torch.zeros_like(has))
        alive=torch.ones_like(first)
        can_absorb=first
        rows=[]; actions=[]; preactivation=[]; means=[]; std=[]; masks=[]; states=[]; history=[]; valid_history=[]
        for t in range(h+1):
            z=self.Encoder_frozen_params(x)
            a,info=self.model.pi(z,None)
            if verify:
                assert_sample(a,info)
            states.append(x); history.append(hist if t==0 else past); valid_history.append(has if t==0 else eff)
            actions.append(a); preactivation.append(info["u_raw"])
            means.append(info["mu_raw"]); std.append(info["log_std"].exp()); masks.append(alive)
            entropy=-self.cfg.entropy_coef*info["scaled_entropy"].squeeze(-1)/(h+1)
            presat=torch.where(alive,sat(info["mu_raw"]),0.)/(h+1)
            if t==h:
                q=self.gr**t * torch.where(alive,self.Q_frozen_params(z,a),0.)
                cost=self.gc**t * torch.where(alive,self.CostValues_frozen_params(z,a),0.)
                rows.append((q,torch.zeros_like(q),cost,entropy,presat))
                break
            post,hist2,eff2,reward,geo=self.tensor_step(x,a,past,eff,mover,previous,has_prev)
            cost=self.CostHeads_frozen_params(z,a)
            rows.append((self.gr**t*torch.where(alive,reward,0.),
                         self.gc**t*torch.where(alive,geo,0.),
                         self.gc**t*torch.where(alive,cost,0.),entropy,presat))
            alive,can_absorb=absorb(alive,can_absorb,self.phys.goal(post))
            x,past,previous=(post.detach(),hist2.detach(),a.detach()) if detached else (post,hist2,a)
            eff,has_prev=eff2,torch.ones_like(has_prev)
        return torch.stack([torch.stack(r) for r in rows]),dict(actions=actions,mu=means,u=preactivation,std=std,alive=masks,obs=states,history=history,has=valid_history)

    def losses(self,terms,scale,weight,coefficient,kappa=None):
        total,base,k=super().loss(terms[:,:4],scale,weight,kappa=kappa)
        fifth=coefficient*terms[:,4].mean(-1)
        return total+fifth.sum(),torch.cat((base,fifth[:,None]),1),k


def inputs(data):
    return tuple(data[k][0] for k in ("obs","partner_history","partner_has","prev_action","has_prev","first_lifecycle"))


def vector(loss,params):
    result=torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True)
    return torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1)
                      for g,p in zip(result,params,strict=True)])


def cos(a,b):
    norm=a.norm()*b.norm()
    if float(norm)==0:
        return None
    return float((a.dot(b)/norm).clamp(-1.,1.))


def norm(x):
    return float(x.norm())
