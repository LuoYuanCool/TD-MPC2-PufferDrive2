"""H3 with shared reparameterizations and separate dynamic-gradient switches."""
from contextlib import contextmanager
import torch
from torch import nn
from cv11_model import (v9, cv4, vec, options, task_scores, safety_members,
                        masked_mean, valid_actor_states)
from coordinate import BranchLearner

@contextmanager
def fixed_dynamics(model):
    # Q, task and safety calls below use the native parameter-detached interfaces.
    # Only the learned transition still needs a temporary parameter freeze.
    active=[p for p in model._dynamics.parameters() if p.requires_grad]
    try:
        for p in active: p.requires_grad_(False)
        yield
    finally:
        for p in active: p.requires_grad_(True)


def sampled_action(model, z, noise):
    # pi for a single task, without re-computing entropy on the imagined suffix.
    mu, raw = model._pi(z).chunk(2, dim=-1)
    std = v9.math.log_std(raw, model.log_std_min, model.log_std_dif).exp()
    return (mu + noise * std).tanh()


def integrate(steps, start, clean, tail):
    """steps is an iterator of (drive, joint, next_clock_alive), followed by tail()."""
    u = start.float()
    w = u * clean
    jd = jt = jp = torch.zeros_like(u)
    h = 0
    for r, event, alive in steps:
        pn, pg, pc, pb = event.split(1, -1)
        jd = jd + (.95 ** h) * u * r
        jt = jt + (.99 ** h) * w * pg
        jp = jp + w * (pc + pb)
        u = u * (pn + pc) * alive
        w = w * pn * alive
        h += 1
    drive, sg, p = tail()
    return jd + (.95 ** h)*u*drive, jt + (.99 ** h)*w*sg, jp + w*p


def rollout(ag, read, z0, a0, noise, clean, valid, full, reward=True, risk=True):
    z,a = z0,a0
    def steps():
        nonlocal z,a
        for eps in noise:
            r, event = read(z, a)
            nxt = ag.model.next(z, a, None)
            z = nxt if full else nxt.detach()
            alive = ag.before_deadline(z)
            # Expired rows carry no weight, including the terminal query.
            z = torch.where(alive, z, 0.)
            a = sampled_action(ag.model, z, eps)
            yield r, event, alive

    def tail():
        # Exactly one sampled pair of Q heads for the reward path. Risk has no dropout.
        drive = ag.model.Q(z,a,None,return_type='avg',detach=True) if reward else 0.
        sg = task_scores(ag,z,a)[0] if reward else 0.
        p = safety_members(ag,z,a,detach=True)[0].mean(0) if risk else 0.
        return drive, sg, p
    return integrate(steps(), valid & ag.before_deadline(z0), clean, tail)


def gradient_metrics(pairs, which, params, lam):
    # All signs below mean desired ascent. The safety objective is negative risk.
    grads = {k:(-vec(r,params), -vec(p,params)) for k,(r,p) in pairs.items()}
    sr,sp = grads[False]
    fr,fp = grads[True]
    dr,dp = fr-sr,fp-sp
    gr,gp = grads[which[0]][0],grads[which[1]][1]
    def cos(a,b):
        n = float(a.norm()*b.norm())
        return float(a@b)/n if n else None
    return dict(reward_stop=float(sr.norm()),reward_full=float(fr.norm()),
        safety_stop=float(sp.norm()),safety_full=float(fp.norm()),
        reward_temporal=float(dr.norm()),safety_temporal=float(dp.norm()),
        cos_reward_full_stop=cos(sr,fr),cos_safety_full_stop=cos(sp,fp),
        cos_temporal=cos(dr,dp),cos_selected=cos(gr,gp),
        reward_applied=float(gr.norm()/(1+lam)),safety_applied=float(gp.norm()*lam/(1+lam)),
        reward_temporal_applied=float(dr.norm()/(1+lam)) if which[0] else 0.,
        safety_temporal_applied=float(dp.norm()*lam/(1+lam)) if which[1] else 0.,
        safety_if_full_increment=float(dp.norm()*lam/(1+lam)))


class Learner(BranchLearner):
    """The inherited branch is always I. C_v11 letters only select H3 gradient paths."""
    def __init__(self, ag, cal, spec, readout):
        assert ag.branch=='I' and spec['detach_safety'] and spec['explicit']
        super().__init__(ag,cal,[])
        self.online = readout
        self.which = spec['reward_bptt'], spec['risk_bptt']
        self.h = spec['imagine_h']
        assert (self.h,self.online is None) in ((0,True),(3,False))

    def objectives(self, z, packed, *, both=False, update_scale=True, horizon=3):
        ag=self.agent
        valid=valid_actor_states(packed[...,:1].bool() | packed[...,3:4].bool())
        clean=torch.cat([packed[...,5:6],packed[-1:,:,8:9]],0)
        amplitude=packed[:1,:,6:7]
        z=torch.where(valid,z.detach(),0.)
        a,info=ag.model.pi(z,None)
        with torch.set_grad_enabled(horizon==0):
            drive=ag.model.Q(z,a,None,return_type='avg',detach=True)
            sg,ps,_=task_scores(ag,z,a)
            goal=clean*amplitude*sg
            if update_scale:
                ag.scale.update((drive+goal)[0])
        eps=[torch.randn_like(a) for _ in range(horizon)]
        def path(full, reward=True, risk=True):
            if not horizon:
                p = safety_members(ag,z,a,detach=True)[0].mean(0)
                return integrate((),valid & ag.before_deadline(z),clean,lambda:(drive,sg,p))
            return rollout(ag,self.online.read,z,a,eps,clean,valid,full,reward,risk)
        def losses(d,t,p):
            obj=ag.cfg.entropy_coef*info['scaled_entropy'] + ag.scale(d+amplitude*t)
            return -(masked_mean(obj,valid,(1,2))*self._rho_pi).mean(),masked_mean(p,valid)/self.pid.scale
        fr,fp=self.which
        # Compute the reward path first. If we also need the other graph, reproduce
        # the native Q dropout mask and head draw, advancing the stream only once.
        with fixed_dynamics(ag.model):
            if both:
                with torch.random.fork_rng(devices=[ag.device]):
                    stop=path(False)
                full=path(True)
                pairs={False:losses(*stop),True:losses(*full)}
                selected=pairs[fr][0],pairs[fp][1]
                vals=(full if fr else stop)[:2]+(full if fp else stop)[2:]
            else:
                pairs=None
                d,t,p=path(fr,risk=fp==fr)
                if fp!=fr:
                    p=path(fp,reward=False)[2]
                vals=(d,t,p)
                selected=losses(*vals)
        return selected,pairs,vals,(valid,a,info,drive,goal,ps),((stop,full) if both else None)

    def update(self,batch_tuple,k,*,outcome=None,compute_grad_diag=False):
        if self.h==0:
            return super().update(batch_tuple,k,outcome=outcome,compute_grad_diag=compute_grad_diag)
        ag=self.agent
        obs,act,rew,packed,task,long=batch_tuple
        assert task is None
        step=k+1
        diag=step%2000==0
        self.task_diag=None
        torch.compiler.cudagraph_mark_step_begin()
        if outcome is not None: self.joint_count+=1
        probe=compute_grad_diag or (outcome is not None and self.joint_count%options['diag_every_joint']==1)
        if probe or outcome is not None:
            _,stats=self._update_world_model_only(obs,act,rew,packed,task,outcome,probe)
        else:
            _,stats=self._wm_update_captured(obs,act,rew,packed,task)
        stats=dict(stats)
        with torch.no_grad():
            z=ag.model.encode(obs,None)
        stats.update(self.online.update(z,act,packed,rew))
        ag.model.train()
        ag.model.target_task_values.eval()
        ag.model.target_cost_values.eval()
        (reward,cost),pairs,vals,local,_=self.objectives(z,packed,both=diag)
        pid=self.pid.step()
        lam=pid['lambda_eff']
        l=self._lam_buf.fill_(lam).detach()
        d=self._d_buf.fill_(pid['d_k']).detach()
        loss=(reward+l*(cost-d))/(1.+l)
        params=self.pi_params
        grads={}
        if diag:
            grads=gradient_metrics(pairs,self.which,params,lam)
            before=nn.utils.parameters_to_vector(params).detach()
        loss.backward()
        pi_grad=nn.utils.clip_grad_norm_(params,ag.cfg.grad_clip_norm)
        ag.pi_optim.step()
        if diag:
            after=nn.utils.parameters_to_vector(params).detach()
            grads.update(grad_norm=float(pi_grad),after_clip=float(torch.stack([p.grad.norm() for p in params]).norm()),
                         adam_step=float((after-before).norm()),scale=float(ag.scale.value),step=step,
                         lambda_eff=lam,p_obs=pid['p_obs'],b_P=self.pid.scale,d_k=pid['d_k'],
                         budget=self.pid.scale*pid['d_k'])
            cv4.base.write_jsonl(self.logs['m1'],grads)
        ag.pi_optim.zero_grad(set_to_none=True)
        with torch.no_grad():
            ag.model.lagrange_multiplier.copy_(l)
            ag.model.actor_update_count.add_(1)
        ag.model.soft_update_target_Q()
        ag.soft_update_cost()
        with torch.no_grad():
            ag.model.target_task_values.params.lerp_(ag.model.task_values.params.data,ag.cfg.tau)
        ag.model.eval()
        if outcome is not None or probe:
            self.task_diag=dict(self.task_diag or {},**dict(zip(('pTD','xTD','pMC','xMC','weighted_td','weighted_mc'),self.loss_record.tolist())))
        if compute_grad_diag:
            valid,a,info,drive,goal,ps=local
            with torch.no_grad():
                p,x,q=safety_members(ag,z,a,detach=True)
                stats.update(pi_loss=loss.detach(),pi_unconstrained_loss=reward.detach(),pi_grad_norm=pi_grad.detach(),
                    pi_entropy=masked_mean(info['entropy'],valid),pi_scale=ag.scale.value.mean(),
                    pred_Q=masked_mean(q.mean(0),valid),pred_P=masked_mean(p.mean(0),valid),
                    J_D=masked_mean(vals[0],valid),J_T=masked_mean(vals[1],valid),J_P=masked_mean(vals[2],valid),
                    cost_batch=cost.detach(),actor_update_count=ag.model.actor_update_count.float(),
                    q_drive=masked_mean(drive,valid),clean_m_sg=masked_mean(goal,valid),
                    p_safe=masked_mean(ps,valid & torch.cat([packed[...,5:6],packed[-1:,:,8:9]],0).bool()),**pid)
        return stats,grads
