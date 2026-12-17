"""Scratch H3 actor update. Inherit the tested V11 rollouts and V10-I isolation."""
from unittest.mock import patch
import torch
from torch import nn
from cv13_model import v9, cv4, options, VehiclePID, B_P, masked_mean, safety_members,vec
from C_v11.imagination import Learner as V11Learner, gradient_metrics, integrate
from C_v11.imagination import fixed_dynamics,rollout,valid_actor_states,task_scores
from entropy13 import actor_start,measure

class Learner(V11Learner):
    def __init__(self,ag,cal,spec,readout):
        with patch.object(v9,"VehiclePID",VehiclePID):
            super().__init__(ag,cal,spec,readout)
        assert self.route=="I" and self.pid.scale==B_P and self.pid.total['n']==0
        self.first_risk=None
        self.imagination_rng=torch.Generator(device=ag.device).manual_seed(
            spec['imagination_seed_base']+spec['seed']).get_state()

    def state_dict(self):
        return dict(**super().state_dict(),imagination_rng=self.imagination_rng,first_risk=self.first_risk)

    def load_state_dict(self,state):
        super().load_state_dict(state)
        self.imagination_rng=state['imagination_rng'].clone()
        self.first_risk=state['first_risk']

    def note_risk(self,step,lam,norm):
        if not self.first_risk and norm>0:
            self.first_risk=dict(step=step,lambda_eff=lam,applied=norm)

    def update(self,batch_tuple,k,*,outcome=None,compute_grad_diag=False):
        assert self.h==3
        ag=self.agent
        obs,act,rew,packed,task,long=batch_tuple
        assert task is None
        step=k+1
        diag=step%2000==0 or (not self.first_risk and self.pid.readings["lambda_eff"]>0)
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
        with torch.random.fork_rng(devices=[ag.device]):
            torch.cuda.set_rng_state(self.imagination_rng,ag.device)
            (reward,cost),pairs,vals,local,_=self.objectives(z,packed,both=diag)
            self.imagination_rng=torch.cuda.get_rng_state(ag.device)
        pid=self.pid.step()
        lam=pid['lambda_eff']
        l=self._lam_buf.fill_(lam).detach()
        d=self._d_buf.fill_(pid['d_k']).detach()
        loss=(reward+l*(cost-d))/(1.+l) if lam else reward
        params=self.pi_params
        grads={}
        if diag:
            grads=gradient_metrics(pairs,self.which,params,lam)
            if step%2000==0:
                valid,a,info,*_=local
                eligible=valid & torch.cat([packed[...,5:6],packed[-1:,:,8:9]],0).bool()
                grads.update(measure(info,a,vals[2],eligible,valid,params,reward,lam,self._rho_pi,ag.cfg.entropy_coef,masked_mean,vec))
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
            self.note_risk(step,lam,grads["safety_applied"])
            if step%2000==0:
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
    def objectives(self, z, packed, *, both=False, update_scale=True, horizon=3):
        ag=self.agent
        valid=valid_actor_states(packed[...,:1].bool() | packed[...,3:4].bool())
        clean=torch.cat([packed[...,5:6],packed[-1:,:,8:9]],0)
        amplitude=packed[:1,:,6:7]
        z=torch.where(valid,z.detach(),0.)
        a,info=actor_start(ag.model,z)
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
                with torch.random.fork_rng(devices=[ag.device] if z.is_cuda else []):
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
