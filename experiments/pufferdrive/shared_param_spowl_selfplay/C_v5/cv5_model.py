"""C_v5 uses the C_v4 network, reward decoder, planner and original 5M PID course."""
from dataclasses import replace
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from C_v4 import model as cv4
from C_v4.model import policy_actions


def create_agent(driver_or_layout, *, seed=1, compile_flag=True, reward_discount=0.99,
                 cost_discount=0.997):
    # TD-MPC2 computes discount during construction. Fix both limits so the constructor,
    # all future world-model updates and both planners see a single identical discount.
    load_cfg = cv4.load_spowl_cfg_and_safety

    def configure(**kwargs):
        cfg, safety = load_cfg(**kwargs)
        return replace(cfg, discount_min=reward_discount, discount_max=reward_discount), {
            **safety, "cost_discount": cost_discount
        }

    with patch.object(cv4, "HERE", HERE), patch.object(cv4, "load_spowl_cfg_and_safety", configure):
        agent, cfg, safety = cv4.create_agent(driver_or_layout, seed=seed, compile_flag=compile_flag)
    if float(agent.discount) != reward_discount or float(agent.cost_discount) != cost_discount:
        raise RuntimeError("Constructed agent disagrees with requested reward or cost discount")
    return agent, cfg, safety


class BranchSafetyCourse(cv4.SafetyCourse):
    def __init__(self, actor_constraint):
        super().__init__()
        self.actor_constraint = actor_constraint

    def step(self, cost, completed):
        state = super().step(cost, completed)
        # Keep PID telemetry and safety critics live for A. The parent learner gets
        # its actor multiplier directly from lam_k, including its loss normalization.
        if not self.actor_constraint:
            state.update(lam_k=0., lambda_eff=0.)
        return state


class Learner(cv4.CV4Learner):
    def __init__(self, agent, *, actor_constraint):
        super().__init__(agent)
        self.pid = BranchSafetyCourse(actor_constraint)
