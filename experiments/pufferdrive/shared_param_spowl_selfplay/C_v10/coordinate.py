"""One-directional interference correction. Only V9-D is instantiated."""
import csv
import numpy as np
import torch
from torch import nn
from copy import deepcopy
from cv10_model import (ROOT, v9, cv4, safety_members, task_scores, masked_mean, valid_actor_states,
                        vec, parts, projection, options)
from marginal import marginal, alignment, holdout
base=cv4.base

def shuffle_series():
    path=ROOT/'configs/shuffle.npz'
    if not path.exists():
        end=ROOT/'G/logs/complete.json'
        if not end.exists(): raise ValueError('W requires all 50000 G updates')
        rows=np.loadtxt(ROOT/'G/logs/projection.csv',delimiter=',',ndmin=2)
        assert np.array_equal(rows[:,0],np.arange(250001,300001))
        gen=np.random.default_rng(10010)
        ix=np.concatenate([gen.permutation(np.arange(start,start+5000)) for start in range(0,50000,5000)])
        raw=rows[:,1].astype(np.float32)
        assert np.isfinite(raw).all() and raw.min()>=0 and raw.max()<=1
        tmp=path.with_suffix('.tmp.npz')
        np.savez(tmp,source_update=ix+250001,used=raw[ix],original=raw)
        tmp.replace(path)
    with np.load(path) as data:
        assert len(data['used'])==50000 and np.array_equal(data['used'],data['original'][data['source_update']-250001])
        return data['used']

class BranchLearner(v9.Learner):
    def __init__(self,ag,cal,history):
        super().__init__(ag,cal,history)
        self.route=ag.branch
        if self.route in ('C','I'):
            # Both TD and full-life MC call predictions(...,'cost_values') in the
            # inherited WM step. Detached network reads for the Actor stay differentiable in a.
            orig=ag.predictions
            def separate(z,a,kind,*,detach=False):
                if kind=='cost_values' and not detach:
                    z=z.detach()
                return orig(z,a,kind,detach=detach)
            ag.predictions=separate
        self.permuted=shuffle_series() if self.route=='W' else None
        self.hold=holdout(ag) if self.route=='R' else None

    def update(self,batch_tuple,k,*,outcome=None,compute_grad_diag=False):
        ag=self.agent
        obs,act,rew,packed,task,long=batch_tuple
        step=k+1
        diag=step%2000==0
        g=self.route
        log=compute_grad_diag
        self.task_diag=None
        torch.compiler.cudagraph_mark_step_begin()
        if outcome is not None: self.joint_count+=1
        probe=log or (outcome is not None and self.joint_count%options['diag_every_joint']==1)
        if probe or outcome is not None:
            z,stats=self._update_world_model_only(obs,act,rew,packed,task,outcome,probe)
        else:
            z,stats=self._wm_update_captured(obs,act,rew,packed,task)
        stats=dict(stats)
        valid=valid_actor_states(packed[...,:1].bool() | packed[...,3:4].bool())
        assert valid.shape==z.shape[:-1]+(1,) and long.shape==(1,z.shape[1],1)
        ag.model.train()
        ag.model.target_task_values.eval()
        ag.model.target_cost_values.eval()
        a,info=ag.model.pi(z,task)
        drive=ag.model.Q(z,a,task,return_type='avg',detach=True)
        sg,ps,_=task_scores(ag,z,a)
        clean=torch.cat([packed[...,5:6],packed[-1:,:,8:9]],0)
        goal=clean*packed[:1,:,6:7]*sg
        qs=drive+goal
        ag.scale.update(qs[0])
        objective=ag.cfg.entropy_coef*info['scaled_entropy']+ag.scale(qs)
        reward=-(masked_mean(objective,valid,(1,2))*self._rho_pi).mean()
        p,x,q=safety_members(ag,z,a,detach=True)
        cp=p.mean(0)*clean
        raw=masked_mean(cp,valid)
        b=self.pid.scale
        cost=raw/b
        pid=self.pid.step()
        lam=pid['lambda_eff']
        self._lam_buf.fill_(lam)
        self._d_buf.fill_(pid['d_k'])
        l=self._lam_buf.detach()
        d=self._d_buf.detach()
        numerator=reward
        if g=='B': numerator=reward+l*(raw-b*d)
        elif g not in ('A','C'): numerator=reward+l*(cost-d)
        loss=numerator/(1.+l)
        grads={}
        params=self.pi_params
        def grad(y): return vec(y,params)
        if diag or g in ('G','W'):
            obj=parts(ag,goal,cp,valid,self._rho_pi,long,b)
            cs,tl=grad(obj['CS']),grad(obj['TL'])
            shuf=cs.new_tensor(self.permuted[k-250000]) if g=='W' else None
            pr=projection(cs,tl,l,shuf)
            if g in ('G','W'):
                loss=loss+pr['w'].detach()*obj['TL']
            if diag:
                gr,cl,ts=grad(reward),grad(obj['CL']),grad(obj['TS'])
                gc=grad(cost)
                gt=grad(-(masked_mean(ag.scale(goal),valid,(1,2))*self._rho_pi).mean())
                expect=gr+l*gc*(0 if g in ('A','C') else b if g=='B' else 1.)
                expect=expect/(1+l)
                if g in ('G','W'): expect=expect+pr['w']*tl
                err=float((grad(loss)-expect).abs().max())
                torch.testing.assert_close(cs+cl,gc,atol=1e-5,rtol=2e-4)
                torch.testing.assert_close(ts+tl,gt,atol=1e-5,rtol=2e-4)
                if err>1e-5:raise RuntimeError(f'combined gradient {err}')
                gain=0 if g in ('A','C') else (b if g=='B' else 1.)
                grads.update(g_R=float(gr.norm()),g_T=float(gt.norm()),g_C=float(gc.norm()),
                    g_CS=float(cs.norm()),g_CL=float(cl.norm()),g_TL=float(tl.norm()),g_TS=float(ts.norm()),
                    g_effective=float((expect-gr/(1+l)).norm()),g_explicit=float(gc.norm()*gain*lam/(1+lam)),
                    err=err,fraction_L=float(long.float().mean()),weight_L=float(masked_mean(long.float(),valid)),
                    task_weight_L=float((masked_mean(long.float(),valid,(1,2))*self._rho_pi).mean()),
                    task_weight_S=float((masked_mean((~long).float(),valid,(1,2))*self._rho_pi).mean()),
                    clean_weight_L=float(masked_mean(long*clean,valid)),clean_weight_S=float(masked_mean((~long)*clean,valid)),
                    **alignment(cs,tl,'SL'),**alignment(cl,ts,'LS'),**alignment(cs,ts,'SS'),**alignment(cl,tl,'LL'))
                if g=='R':
                    with torch.random.fork_rng(devices=[ag.device]):
                        rng=np.random.default_rng(10010+step)
                        for j in range(20):
                            ix=np.r_[rng.permutation(128),128+rng.permutation(128)]
                            mask=long[:,ix]
                            rand=parts(ag,goal,cp,valid,self._rho_pi,mask,b)
                            left,right=grad(rand['CS']),grad(rand['TL'])
                            base.write_jsonl(self.logs['random'],dict(step=step,draw=j,cs=float(left.norm()),tl=float(right.norm()),
                                weight_L=float(masked_mean(mask.float(),valid)),**alignment(left,right,'SL')))
                        # U0 below is the actual Adam step. U1–3 are disposable replicas.
                        finish=marginal(self,step,loss,obj,pr,self.hold)
            before=nn.utils.parameters_to_vector(params).detach()
        loss.backward()
        pi_grad=nn.utils.clip_grad_norm_(params,ag.cfg.grad_clip_norm)
        ag.pi_optim.step()
        ag.pi_optim.zero_grad(set_to_none=True)
        if diag or g in ('G','W'):
            move=(nn.utils.parameters_to_vector(params).detach()-before).norm()
            if g in ('G','W'):
                vals=torch.stack([pr[t] for t in ('c','used','kappa','w','ns','nl','extra','bound','cos')]+[l,pi_grad,move]).tolist()
                if not np.isfinite(vals).all() or vals[6]>vals[7]+1e-6:raise FloatingPointError(vals)
                self.logs['projection'].write(','.join(map(str,[step,*vals,int(vals[3]>0),int(vals[-2]>20)]))+'\n')
            if diag:
                grads.update(adam_step=float(move),clip=int(pi_grad>20),grad_norm=float(pi_grad),
                    lambda_eff=lam,entropy=float(masked_mean(info['entropy'].detach(),valid)),scale=float(ag.scale.value),
                    step=step)
                base.write_jsonl(self.logs['m1'],grads)
                if g=='R':
                    with torch.random.fork_rng(devices=[ag.device]):finish(grads)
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
        if log:
            stats.update(pi_loss=loss.detach(),pi_unconstrained_loss=reward.detach(),pi_grad_norm=pi_grad.detach(),
                pi_entropy=masked_mean(info['entropy'].detach(),valid),pi_scale=ag.scale.value.detach().mean(),
                pred_P_clean=raw.detach(),pred_Q=masked_mean(q.mean(0),valid).detach(),
                cost_batch=cost.detach(),actor_update_count=ag.model.actor_update_count.float().detach(),
                q_drive=masked_mean(drive.detach(),valid),clean_m_sg=masked_mean(goal.detach(),valid),
                p_safe=masked_mean(ps.detach(),valid & clean.bool()),**pid)
        return stats,grads
