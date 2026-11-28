"""Finite-masked Adaptive SPOWL MPPI and action-level bootstrap decision."""
import torch
from common import math


def bootstrap_ci(values, draws=1000, confidence=95):
    """Resample each ensemble with replacement and interpolate percentile endpoints."""
    width, members = values.shape
    ids = torch.randint(members,(width,draws,members),device=values.device)
    means = values.gather(1,ids.reshape(width,-1)).reshape(width,draws,members).mean(-1)
    sorted_means = means.sort(-1).values
    tail = (100-confidence)/200

    def percentile(p):
        x = p*(draws-1)
        low = int(x)
        high = min(low+1,draws-1)
        return sorted_means[:,low].lerp(sorted_means[:,high],x-low)

    return percentile(tail), percentile(1-tail)


def eligible_elites(reward,cost,finite,num_prior,elites):
    prior = finite[:,:num_prior]
    n = prior.sum(1)
    r = torch.where(prior,reward[:,:num_prior],0).sum(1)/n.clamp_min(1)
    c = torch.where(prior,cost[:,:num_prior],0).sum(1)/n.clamp_min(1)
    improved = finite & (reward>=r[:,None]) & (cost<=c[:,None]) & (n[:,None]>0)
    count = improved.sum(1)
    fallback = torch.cat((prior,torch.zeros_like(finite[:,num_prior:])),1)
    selected = torch.where(count[:,None]>0,improved,fallback)
    score, ix = reward.masked_fill(~selected,-torch.inf).topk(elites,dim=1)
    return score,ix,count,n


def action_gate(plan,policy,has_prior,has_elite,qplan,cplan,qlow,chigh,policy_finite):
    valid_policy = policy_finite & has_prior & torch.isfinite(policy).all(-1)
    valid_plan = (has_elite & torch.isfinite(plan).all(-1) & torch.isfinite(qplan) & torch.isfinite(cplan))
    accept = valid_policy & valid_plan & (qplan>=qlow) & (cplan<=chigh)
    selected = torch.where(accept[:,None],plan,policy)
    # Failed lanes are explicitly reset by the caller. This internal zero
    # placeholder is never sent to the environment on a failed lane.
    return torch.where(valid_policy[:,None],selected,0),accept,~valid_policy


class SafePlanning:
    def imagine(self,z,actions):
        cfg = self.cfg
        reward = torch.zeros_like(z[...,:1])
        total_cost = torch.zeros_like(reward)
        local_cost = torch.zeros_like(reward)
        alive = torch.ones_like(reward,dtype=torch.bool)
        valid = torch.isfinite(z).all(-1)
        rd = cd = 1.
        for a in actions.unbind(0):
            r_logits = self.model.reward(z,a,None)
            c_logits = self.predictions(z,a,"cost_heads")
            r = math.two_hot_inv(r_logits,cfg)
            c = math.two_hot_inv(c_logits,cfg)
            z = self.model.next(z,a,None)
            terminal = self.model.termination(z,None)
            valid = (valid & torch.isfinite(a).all(-1) & torch.isfinite(z).all(-1)
                     & torch.isfinite(r_logits).all(-1) & torch.isfinite(c_logits).all(-1).all(0)
                     & torch.isfinite(r).all(-1) & torch.isfinite(c).all(0).all(-1)
                     & torch.isfinite(terminal).all(-1))
            reward = reward+rd*torch.where(alive,r,0)
            total_cost = total_cost+cd*torch.where(alive,c.mean(0),0)
            local_cost = local_cost+torch.where(alive,c.amax(0),0)
            alive = alive & (terminal<=.5)
            rd *= self.discount
            cd *= self.cost_discount
        a,_ = self.model.pi(z,None)
        q_logits = self.model.Q(z,a,None,return_type="all")
        q = math.two_hot_inv(q_logits,cfg)
        # As in the original TD-MPC2 planning path, reward uses two of five
        # Qs. The cost aggregate uses all five (the configured sample size).
        realized_q = q[torch.randperm(cfg.num_q,device=z.device)[:2]].mean(0)
        c_logits = self.predictions(z,a,"cost_values")
        c = math.two_hot_inv(c_logits,cfg)
        valid = (valid & torch.isfinite(a).all(-1) & torch.isfinite(q).all(0).all(-1)
                 & torch.isfinite(c).all(0).all(-1)
                 & torch.isfinite(q_logits).all(-1).all(0) & torch.isfinite(c_logits).all(-1).all(0))
        reward = (reward+rd*torch.where(alive,realized_q,0)).squeeze(-1)
        total_cost = (total_cost+cd*torch.where(alive,c.mean(0),0)).squeeze(-1)
        valid = valid & torch.isfinite(reward)&torch.isfinite(total_cost)
        return reward,total_cost,local_cost.squeeze(-1),valid

    @torch.no_grad()
    def _plan_spowl(self,obs,first,previous,evaluation):
        cfg = self.cfg
        hp = self.safe["planning"]
        z = self.model.encode(obs,None)
        initial_policy,info = self.model.pi(z,None)
        policy = info["mean"] if evaluation else initial_policy
        qa = math.two_hot_inv(self.model.Q(z,policy,None,return_type="all"),cfg).squeeze(-1).T
        ca = self.cost_values(z,policy,aggregation="all").squeeze(-1).T
        qlow,qhigh = bootstrap_ci(qa,hp["bootstrap_samples"],hp["bootstrap_ci"])
        clow,chigh = bootstrap_ci(ca,hp["bootstrap_samples"],hp["bootstrap_ci"])
        policy_finite = torch.isfinite(qa).all(1)&torch.isfinite(ca).all(1)&torch.isfinite(z).all(1)
        pi_z = z[:,None,:].expand(-1,cfg.num_pi_trajs,-1)
        prior = []
        for step in range(cfg.horizon):
            pi_act,_ = self.model.pi(pi_z,None)
            prior.append(pi_act)
            if step<cfg.horizon-1:
                pi_z = self.model.next(pi_z,pi_act,None)
        prior = torch.stack(prior)
        z = z[:,None,:].expand(-1,cfg.num_samples,-1)
        mean = torch.cat((previous[1:],torch.zeros_like(previous[:1])))
        mean = torch.where(first[None,:,None],0.,mean)
        std = torch.full_like(mean,cfg.max_std)
        shape = (cfg.horizon,obs.shape[0],cfg.num_samples-cfg.num_pi_trajs,cfg.action_dim)
        iterations = []
        for _ in range(cfg.iterations):
            noise = torch.randn(shape,device=obs.device)
            sample = (mean[:,:,None]+std[:,:,None]*noise).clamp(-1,1)
            actions = torch.cat((prior,sample),2)
            reward,cost,local,valid = self.imagine(z,actions)
            scores,ids,improvements,n_prior = eligible_elites(reward,cost,valid,cfg.num_pi_trajs,cfg.num_elites)
            alive = torch.isfinite(scores)
            best = torch.where(alive.any(1,keepdim=True),scores[:,:1],0.)
            score = torch.where(alive,torch.exp(cfg.temperature*(scores-best)),0.)
            normal = score.sum(1,keepdim=True).clamp_min(1e-9)
            score = score/normal
            inds = ids[None,:,:,None].expand(cfg.horizon,-1,-1,cfg.action_dim)
            elite = torch.where(alive[None,:,:,None],actions.gather(2,inds),0.)
            weight = score[None,:,:,None]
            mean = (weight*elite).sum(2)
            std = (weight*(elite-mean[:,:,None]).square()).sum(2).sqrt().clamp(cfg.min_std,cfg.max_std)
            iterations.append(torch.stack((improvements==0,improvements,n_prior,(~valid).sum(1)),1).float())
        has_elite = alive.any(1)
        # The fallback row is excluded from the actual planner action gate.
        selected = math.gumbel_softmax_sample(torch.where(has_elite[:,None],score,torch.ones_like(score)),dim=1)
        plan = elite[0].gather(1,selected[:,None,None].expand(-1,1,cfg.action_dim)).squeeze(1)
        if not evaluation:
            plan = plan+std[0]*torch.randn_like(plan)
        plan = plan.clamp(-1,1)
        q = math.two_hot_inv(self.model.Q(z[:,0],plan,None,return_type="all"),cfg).squeeze(-1)
        qplan = q[torch.randperm(cfg.num_q,device=obs.device)[:2]].mean(0)
        qplan = torch.where(torch.isfinite(q).all(0),qplan,float("nan"))
        cplan = self.cost_values(z[:,0],plan).squeeze(-1)
        action,accepted,failed = action_gate(plan,policy,n_prior>0,has_elite,qplan,cplan,qlow,chigh,policy_finite)
        local = local.gather(1,ids.gather(1,selected[:,None])).squeeze(1)
        extra = torch.stack((qlow,qhigh,clow,chigh,accepted,~accepted&~failed,
                             ~accepted&~failed,failed,local),1)
        return action,mean,torch.cat((torch.stack(iterations).mean(0),extra),dim=1),failed,policy,plan

    @torch.no_grad()
    def step_actions(self,obs,first,mode="full_spowl",evaluation=False):
        torch.compiler.cudagraph_mark_step_begin()
        obs = torch.as_tensor(obs,device=self.device)
        first = torch.as_tensor(first,device=self.device)
        mean = self.plan_mean
        if mode=="full_spowl":
            action,mean,stats,failed,policy,plan = self._plan_spowl(obs,first,mean,evaluation)
            diagnostics = (policy,plan)
        else:
            if mode=="actor_only":
                _,info = self.model.pi(self.model.encode(obs,None),None)
                action = info["mean"]
            else:
                action,mean = self.batch_plan(obs,first,mean,evaluation)
            failed = ~torch.isfinite(action).all(1)
            diagnostics = (action,action)
            stats = torch.zeros((len(obs),13),device=self.device)
        return action.cpu().numpy(), mean, stats.cpu().numpy(), failed.cpu().numpy(), diagnostics
