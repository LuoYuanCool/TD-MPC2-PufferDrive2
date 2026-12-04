"""Read the last MPPI round from the unmodified compiled planner, without changing kernel fusion or RNG."""
import torch
from torch._inductor.codecache import PyCodeCache
from common import math as tm


class PlannerObserver:
    def __init__(self, agent):
        self.cfg = agent.cfg
        self.gamma = agent.discount
        self.plain = torch.compile(agent._plan_batch,options={"triton.cudagraphs":False})
        self.installed = self.active = False
        self.max_reconstruction_error = 0.

    def install(self, inputs):
        with torch.random.fork_rng(devices=[0]):
            self.plain(*inputs)
        # The final selection uses the actual Gumbel elite index and candidate action tensor.
        # This read-only observer targets the installed 2.7.1 kernels, after graph compilation.
        found = []
        for m in PyCodeCache.modules:
            keys = vars(m)
            scoring = [k for k in keys if k.startswith("triton_per_fused__softmax__to_copy_abs_")
                       and "nan_to_num" in k and "sigmoid" in k]
            final = [k for k in keys if k.startswith("triton_poi_fused_clamp_") and k.rsplit("_",1)[1].isdigit()]
            if len(scoring)==len(final)==1:
                found.append((getattr(m,scoring[0]),getattr(m,final[0])))
        if len(found)!=1:
            raise RuntimeError(f"Expected one original compiled evaluation planner; found {len(found)}")
        score_kernel, select_kernel = found[0]
        score_run, select_run = score_kernel.run, select_kernel.run

        def score(*args,**kw):
            if not self.active:
                return score_run(*args,**kw)
            self.round += 1
            last = self.round == self.cfg.iterations
            if last:
                _, _, r0, r1, r2, d0, bias, d1, q = args[:9]
                d2 = args[1]
                b,n = self.cfg.drive_envs,self.cfg.num_samples
                assert q.shape==(2,b,n,1) and bias.numel()==1
                assert r0.shape==r1.shape==r2.shape==(b*n,self.cfg.num_bins)
                self.r_logits = tuple(r.view(b,n,-1).clone() for r in (r0,r1,r2))
                self.term_logits = torch.stack([d.reshape(b,n) + bias for d in (d0,d1,d2)])
                self.q_symlog = q[:,:,:,0].clone()
            out = score_run(*args,**kw)
            if last:self.J = args[0].clone()
            return out

        def select(*args,**kw):
            out = select_run(*args,**kw)
            if not self.active:return out
            index, elites, bank = args[:3]
            b,n = self.cfg.drive_envs,self.cfg.num_samples
            assert elites.shape==(b,self.cfg.num_elites) and bank.shape==(3,b,n,2)
            lane = torch.arange(b,device=bank.device)
            idx = elites[lane,index]
            self.seq = bank[:,lane,idx].transpose(0,1)
            survive = (self.term_logits[:,lane,idx].sigmoid()<=0.5).cumprod(dim=0)
            q = tm.symexp(self.q_symlog[:,lane,idx]).mean(0)
            boot = self.gamma**3 * survive[-1] * q
            j = self.J[lane,idx]
            # Cross-check the score decomposition against each original reward logit tensor.
            r = [tm.two_hot_inv(head[lane,idx],self.cfg)[:,0] for head in self.r_logits]
            reward = r[0]+self.gamma*survive[0]*r[1]+self.gamma**2*survive[1]*r[2]
            error = float((reward+boot-j).abs().max())
            if error > 1e-5:
                raise RuntimeError(f"Selected elite decomposition differs by {error}")
            self.max_reconstruction_error = max(error,self.max_reconstruction_error)
            self.components = torch.stack((j-boot,survive[-1],q,boot,j),dim=1)
            return out
        score_kernel.run, select_kernel.run = score, select
        self.installed = True

    def __call__(self,*inputs):
        if not self.installed:self.install(inputs)
        self.active = True
        self.round = 0
        self.components = None
        try:
            a, mean = self.plain(*inputs)
        finally:
            self.active = False
        if self.round != self.cfg.iterations or self.components is None:
            raise RuntimeError("Missing selected elite score from original kernels")
        return a, mean, self.seq, self.components


def observe_planner(agent):
    return PlannerObserver(agent)
