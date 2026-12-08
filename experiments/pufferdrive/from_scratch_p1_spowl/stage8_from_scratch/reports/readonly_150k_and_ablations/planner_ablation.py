"""Instrument the original planner and isolate the two counterfactual decisions."""
from contextlib import contextmanager
import inspect
import textwrap
from types import MethodType

import torch

from evaluate_v2 import install_reward_planner, reward_scores


SAFE_VARIANTS = ("p1_safe_mppi", "p1_safe_no_fallback", "p1_safe_mincost_fallback")
FIELDS = ("finite", "improvements", "valid_prior", "prior_fallback", "qplan",
          "cplan", "qlow", "qhigh", "clow", "chigh", "accepted",
          "q_reject", "cost_reject", "numeric_fallback", "decision", "min_cost")


def choose(mode, plan, policy, action, accepted, valid_plan, q_bad, c_bad,
           actions, cost, valid):
    """Decision codes: 0 plan, 1 Actor, 2 min-cost, 3 numeric neutral."""
    plan_finite = torch.isfinite(plan).all(-1)
    policy_finite = torch.isfinite(policy).all(-1)
    eligible = valid & torch.isfinite(cost) & torch.isfinite(actions).all(-1).all(0)
    selected_cost, index = cost.masked_fill(~eligible, torch.inf).min(dim=1)
    minimum = actions[0].gather(1, index[:, None, None].expand(-1, 1, 2)).squeeze(1)
    base = torch.where(accepted[:, None], plan, policy)
    decision = (~accepted).long()
    numeric = ~valid_plan
    if mode == "p1_safe_no_fallback":
        execute = valid_plan & plan_finite
        base = torch.where(execute[:, None], plan, policy)
        decision = (~execute).long()
    elif mode == "p1_safe_mincost_fallback":
        # Cost-only and double rejection use min cost. Q-only retains Actor.
        execute = ~accepted & c_bad & valid_plan & torch.isfinite(selected_cost)
        base = torch.where(execute[:, None], minimum, base)
        decision = torch.where(execute, 2, decision)
        numeric |= (~accepted & c_bad & ~torch.isfinite(selected_cost))
    else:
        # Preserve the historical normal execution path.
        base = torch.where(numeric[:, None], policy, action)
    neutral = ((decision == 1) & ~policy_finite) | ~torch.isfinite(base).all(-1)
    base = torch.where(neutral[:, None], 0., base)
    decision = torch.where(neutral, 3, decision)
    return base, decision, numeric | neutral, selected_cost


def install_safe(agent, api, mode):
    source = textwrap.dedent(inspect.getsource(api.SafePlanning._plan_spowl))
    # Keep the sampler, RNG draws, ensemble decoding and elite computation intact.
    source = api.replace_once(source, "    prior = []",
        "    self.context.start(cfg.num_pi_trajs)\n    prior = []")
    source = api.replace_once(source, "pi_z = self.model.next(pi_z,pi_act,None)",
        "pi_z = self.context.move(pi_act)")
    source = api.replace_once(source, "    local = local.gather",
        """    finite_gate = (torch.isfinite(qplan) & torch.isfinite(cplan) &
                   torch.isfinite(qlow) & torch.isfinite(chigh))
    finite_input = has_elite & torch.isfinite(plan).all(-1)
    q_bad = finite_input & finite_gate & (qplan < qlow)
    c_bad = finite_input & finite_gate & (cplan > chigh)
    original = torch.where((failed | ~finite_gate)[:,None],policy,action)
    action,decision,numeric,min_cost = choose(mode,plan,policy,original,accepted,
        finite_input,q_bad,c_bad,actions,cost,valid)
    numeric |= ~finite_gate | ~policy_finite | failed
    self.gate_rows = torch.stack(((valid.sum(1)),improvements,n_prior,improvements==0,
        qplan,cplan,qlow,qhigh,clow,chigh,accepted,q_bad,c_bad,numeric,decision,min_cost),1)
    self.iteration_rows = torch.stack(iterations)
    failed = ~torch.isfinite(action).all(-1)
    local = local.gather""")
    ns = dict(torch=torch, math=api.math, bootstrap_ci=api.bootstrap_ci,
              eligible_elites=api.eligible_elites, action_gate=api.action_gate,
              choose=choose, mode=mode)
    exec(compile(source, __file__, "exec"), ns)
    agent._plan_spowl = MethodType(ns["_plan_spowl"], agent)


def install_cross(agent, api, prior, terminal):
    """Every query encodes physical obs with the checkpoint owning that head."""
    install_reward_planner(agent, api)
    # Build from the original source; runtime patches stay local to this process.
    source = textwrap.dedent(inspect.getsource(api.SafePlanning._plan_spowl))
    start, end = source.index("    qa = "), source.index("    pi_z = ")
    source = source[:start] + (
        '    shape_ci = (len(obs), hp["bootstrap_samples"], cfg.num_q)\n'
        '    torch.randint(cfg.num_q, shape_ci, device=obs.device)\n'
        '    torch.randint(cfg.num_q, shape_ci, device=obs.device)\n'
    ) + source[end:]
    source = api.replace_once(source, "pi_z = z[:,None,:].expand(-1,cfg.num_pi_trajs,-1)",
        "pi_z = prior_model.encode(obs,None)[:,None,:].expand(-1,cfg.num_pi_trajs,-1)")
    source = api.replace_once(source, "    prior = []",
        "    self.context.start(cfg.num_pi_trajs)\n    prior = []")
    source = api.replace_once(source, "pi_act,_ = self.model.pi(pi_z,None)",
        "pi_act,_ = prior_model.pi(pi_z,None)")
    source = api.replace_once(source, "pi_z = self.model.next(pi_z,pi_act,None)",
        """self.context.move(pi_act,encode=False)
            pi_z = prior_model.encode(self.context.x,None).reshape(*pi_act.shape[:-1],-1)""")
    source = api.replace_once(source,
        "scores,ids,improvements,n_prior = eligible_elites(reward,cost,valid,cfg.num_pi_trajs,cfg.num_elites)",
        "scores,ids = reward.masked_fill(~valid,-torch.inf).topk(cfg.num_elites,dim=1)\n"
        "        improvements = valid.sum(1)\n"
        "        n_prior = valid[:,:cfg.num_pi_trajs].sum(1)")
    source = source[:source.index("    q = math.two_hot_inv")] + (
        "    failed = ~has_elite | ~torch.isfinite(plan).all(-1)\n"
        "    metrics = torch.zeros((len(obs),13),device=obs.device)\n"
        "    return plan,mean,metrics,failed,policy,plan\n"
    )
    ns = dict(torch=torch, math=api.math, prior_model=prior.model)
    exec(compile(source, __file__, "exec"), ns)
    agent._plan_spowl = MethodType(ns["_plan_spowl"], agent)
    # Adapt the existing reward scorer's single terminal Actor invocation.
    reward_source = textwrap.dedent(inspect.getsource(reward_scores))
    reward_source = api.replace_once(reward_source, "action, _ = self.model.pi(z, None)",
        """z_pi = (z if terminal_model is self.model else
            terminal_model.encode(self.context.x,None).reshape_as(z))
    action, _ = terminal_model.pi(z_pi, None)""")
    ns = dict(torch=torch, terminal_model=terminal.model)
    exec(compile(reward_source, __file__, "exec"), ns)
    agent.imagine = MethodType(ns["reward_scores"], agent)
