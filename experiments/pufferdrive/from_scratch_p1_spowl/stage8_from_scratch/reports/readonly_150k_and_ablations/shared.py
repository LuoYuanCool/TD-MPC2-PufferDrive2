"""Paths and read-only assertions for Stage 8 v2 diagnostics."""
from contextlib import contextmanager
from pathlib import Path
import json
from copy import deepcopy
import sys

import torch

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path[:0] = [str(ROOT / "v2_unsat_shared"), str(ROOT)]
from common_v2 import DIRS, PROTOCOL, EVAL_SEED, assets, atomic, write_json
from learner_v2 import cut_config, make_v2

STEPS = (100000, 150000)
BASE = ("actor_only", "p1_reward_mppi", "p1_safe_mppi")
SAFE = ("p1_safe_no_fallback", "p1_safe_mincost_fallback")


def read(path):
    return json.loads(path.read_text())


def path_for(arm, step, kind="step"):
    return ROOT / DIRS[arm] / "checkpoints" / f"{kind}-{step:08d}.pt"


def cohort():
    rows = read(ROOT / "configs/validation_cohort.json")
    assert rows == read(assets.PHYS / "stage6_hybrid_phys_mppi/configs/cohorts.json")["history"]
    assert len(rows) == len({(r["scenario_id"], r["target_track_id"]) for r in rows}) == 256
    assert sum(r["start_goal_distance"] >= 2 for r in rows) == 224
    return rows


def load_agent(arm, step):
    state = torch.load(path_for(arm, step), map_location="cpu", weights_only=True, mmap=True)
    assert state["protocol"] == PROTOCOL and state["v2_settings"] == cut_config()
    assert (state["arm"], state["step"]) == (arm, step)
    agent, _ = make_v2(arm, fused=False)
    agent.model.load_state_dict(state["model"], strict=True)
    agent.model.requires_grad_(False).eval()
    agent.partner.requires_grad_(False).eval()
    agent.phys.requires_grad_(False).eval()
    assert all(p.grad is None and not p.requires_grad for p in agent.model.parameters())
    return agent


@contextmanager
def unchanged(modules):
    """Exact value checks, including non-persistent registered buffers."""
    modules = tuple(dict.fromkeys(modules))

    def tensors(module):
        return dict(module.state_dict()) | {
            "buffer/" + k: v for k, v in module.named_buffers()
        }

    snapshot = [{k: v.detach().cpu().clone() if torch.is_tensor(v) else deepcopy(v)
                 for k, v in tensors(m).items()} for m in modules]
    masks = [{k: p.requires_grad for k, p in m.named_parameters()} for m in modules]
    assert all(not sub.training for m in modules for sub in m.modules())
    try:
        yield
    finally:
        for module, before, mask in zip(modules, snapshot, masks, strict=True):
            after = tensors(module)
            assert after.keys() == before.keys()
            for key, value in before.items():
                current = after[key]
                equal = torch.equal(current.detach().cpu(), value) if torch.is_tensor(value) else current == value
                assert equal, f"Mutation: {key}"
            assert all(not sub.training for sub in module.modules())
            assert all(p.grad is None and p.requires_grad == mask[key] for key, p in module.named_parameters())
