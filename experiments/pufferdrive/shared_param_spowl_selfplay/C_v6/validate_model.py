"""Short C_v6 finite-horizon checks. No rollout collection or optimizer steps."""
import argparse
import json
from types import SimpleNamespace

import torch

from cv6_model import (HERE, FiniteHorizonSPOWL, SafetyCourse, base, bellman_targets, check_model,
                       create_agent, masked_mean, tick, valid_actor_states)


class ConstantHeads:
    """Known nonzero terminal values detect leaked bootstrap on both MPPI paths."""
    def reward(self, z, a, task):
        return torch.ones_like(z[..., :1])

    def next(self, z, a, task):
        return torch.cat((z[..., :-1], tick(z[..., -1:], 90)), dim=-1)

    def termination(self, z, task):
        return z[..., :1]

    def pi(self, z, task):
        return torch.zeros_like(z[..., :2]), {}

    def Q(self, z, a, task, return_type):
        q = torch.full_like(z[..., :1], 7.)
        return q.expand(5, *q.shape) if return_type == "all" else q


class PlanningCheck:
    before_deadline = FiniteHorizonSPOWL.before_deadline
    _estimate_value = FiniteHorizonSPOWL._estimate_value
    imagine = FiniteHorizonSPOWL.imagine
    cfg = SimpleNamespace(episode_length=90, num_bins=0, num_q=5, horizon=3)
    discount = .95
    cost_discount = .997
    model = ConstantHeads()

    def predictions(self, z, a, kind):
        c = torch.full_like(z[..., :1], 13. if kind == "cost_values" else 2.)
        return c.expand(5, *c.shape)


def masks_and_planning():
    # reached first, reached last, timeout last, sampling boundary only.
    reached = torch.tensor([[1,0,0,0],[0,0,0,0],[0,1,0,0]], dtype=torch.bool)[...,None]
    limit = torch.zeros_like(reached)
    limit[-1,2] = True
    done = reached | limit
    valid = valid_actor_states(done)
    assert valid.shape == (4,4,1)
    assert valid.squeeze(-1).int().sum(0).tolist() == [1,3,3,4]
    assert valid[0].all()
    ones = torch.ones_like(reached, dtype=torch.float32)
    y, yc = bellman_targets(ones, 2*ones, done, 7*ones, 13*ones, .95, .997)
    assert y[-1,:,0].tolist()[1:3] == [1.,1.] and yc[-1,:,0].tolist()[1:3] == [2.,2.]
    assert torch.isclose(y[-1,3,0], torch.tensor(1.+7.*.95))
    assert torch.isclose(yc[-1,3,0], torch.tensor(2.+13.*.997))
    masked = torch.where(valid, 1., 1000.).requires_grad_()
    criterion = masked_mean(masked,valid) + masked_mean(masked,valid,(1,2)).mean()
    assert criterion.item() == 2.
    grad, = torch.autograd.grad(criterion, masked)
    assert torch.equal(grad > 0, valid)
    assert tick(torch.tensor([1./90+2e-6]),90).item() == 0.

    planner = PlanningCheck()
    z = torch.zeros(6, 1, 544)
    z[:,0,-1] = torch.tensor([0., 1., 2., 3., 4., 90.])/90
    z[1,0,-1] += 2e-6
    z[-1,0,0] = 1.   # learned goal on next transition irrespective of remaining time
    actions = torch.zeros(3, 6, 1, 2)
    reward = planner._estimate_value(z,actions,None).reshape(-1)
    safe_reward, cost, local, ok = planner.imagine(z,actions)
    assert ok.all()
    def expected(r,gamma,v):
        return torch.tensor([0., r, r*(1+gamma), r*(1+gamma+gamma**2),
                             r*(1+gamma+gamma**2)+v*gamma**3, r])
    torch.testing.assert_close(reward, expected(1., .95, 7.))
    torch.testing.assert_close(safe_reward.reshape(-1), reward)
    torch.testing.assert_close(cost.reshape(-1), expected(2., .997, 13.))
    torch.testing.assert_close(local.reshape(-1), expected(2., 1., 0.))
    pid = SafetyCourse()
    assert pid.step(1.5,99999)["lambda_eff"] == 0.
    pid.calibrate(.5)
    d = pid.step(.8,199999)
    assert d["beta"] == .25 and abs(d["d_k"] - .5*(1.-.5*100000/4900000)) < 1e-8
    return dict(valid_pi=valid.squeeze(-1).int().tolist(), td_last_step_reward=y[-1,:,0].tolist(),
                td_last_step_cost=yc[-1,:,0].tolist(), td_cases=["reached_first_ignore_later",
                "reached_last","timeout_last","window_end_only"], actor_invalid_gradient_zero=True,
                analytic_tick_residual_cleared=True, budget_ratio_at_200k=d["d_k"]/.5,
                beta_at_200k=d["beta"], planner_cases=["expired","1_tick+residual","2_ticks",
                "3_ticks","4_ticks_bootstrap","predicted_goal_at_1"],
                reward_mppi_score=reward.tolist(), safe_mppi_score=safe_reward.reshape(-1).tolist(),
                safe_mppi_cost=cost.reshape(-1).tolist())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--masks-only", action="store_true")
    args = parser.parse_args()
    result = masks_and_planning()
    if not args.masks_only:
        base.enforce_strict_fp32(1, label="C_v6 model preflight")
        layout = json.loads((HERE.parent/"C_v4/configs/resolved.json").read_text())["native_layout"]
        agent, cfg, _ = create_agent(layout, seed=1, compile_flag=False)
        native = torch.zeros(2,layout["obs_dim"],dtype=torch.float32)
        result["network"] = check_model(agent, native)
        base.atomic_write_json(HERE/"reports/model_validation.json",result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
