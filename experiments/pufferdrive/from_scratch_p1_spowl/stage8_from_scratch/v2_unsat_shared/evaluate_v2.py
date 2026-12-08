"""Independent CUDA entry point for the three fixed-cohort v2 evaluations."""
import argparse
import csv
import inspect
from io import StringIO
import json
from pathlib import Path
import sys
import textwrap
from time import perf_counter
from types import MethodType

import torch

from common_v2 import DIRS, PROTOCOL, assets, atomic, configure_device, native_ddr_library, write_json
from evaluate_stage8 import aggregate, frozen_cohort, rollout
from learner_v2 import cut_config, make_v2


MODES = ("actor_only", "p1_reward_mppi", "p1_safe_mppi")


def reward_scores(self, z, actions):
    from common import math

    reward = torch.zeros_like(z[..., :1])
    alive = torch.ones_like(reward, dtype=torch.bool)
    valid = torch.isfinite(z).all(-1)
    discount = 1.
    self.context.start(actions.shape[2])
    for action in actions.unbind(0):
        logits = self.model.reward(z, action, None)
        immediate = math.two_hot_inv(logits, self.cfg)
        z = self.context.move(action)
        terminal = self.model.termination(z, None)
        valid &= (
            torch.isfinite(action).all(-1) & torch.isfinite(logits).all(-1)
            & torch.isfinite(immediate).all(-1) & torch.isfinite(z).all(-1)
            & torch.isfinite(terminal).all(-1)
        )
        reward += discount * torch.where(alive, immediate, 0.)
        alive &= terminal <= .5
        discount *= self.discount
    action, _ = self.model.pi(z, None)
    logits = self.model.Q(z, action, None, return_type="all")
    decoded = math.two_hot_inv(logits, self.cfg)
    chosen = decoded[torch.randperm(self.cfg.num_q, device=z.device)[:2]].mean(0)
    total = (reward + discount * torch.where(alive, chosen, 0.)).squeeze(-1)
    valid &= (
        torch.isfinite(action).all(-1) & torch.isfinite(logits).all(-1).all(0)
        & torch.isfinite(decoded).all(0).all(-1) & torch.isfinite(total)
    )
    return total, torch.zeros_like(total), torch.zeros_like(total), valid


def install_reward_planner(agent, planner):
    # Derive the evaluation path from the same prior, sampling and elite
    # update code. Drop cost eligibility and the final action fallback.
    source = textwrap.dedent(inspect.getsource(planner.SafePlanning._plan_spowl))
    start, end = source.index("    qa = "), source.index("    pi_z = ")
    # Preserve the bootstrap draws' place in the seeded stream so prior and
    # Gaussian noise are paired with the safe planner at the same state.
    source = source[:start] + (
        '    bootstrap_shape = (len(obs), hp["bootstrap_samples"], cfg.num_q)\n'
        '    torch.randint(cfg.num_q, bootstrap_shape, device=obs.device)\n'
        '    torch.randint(cfg.num_q, bootstrap_shape, device=obs.device)\n'
    ) + source[end:]
    source = planner.replace_once(source, "    prior = []",
                                  "    self.context.start(cfg.num_pi_trajs)\n    prior = []")
    source = planner.replace_once(source, "pi_z = self.model.next(pi_z,pi_act,None)",
                                  "pi_z = self.context.move(pi_act)")
    source = planner.replace_once(
        source,
        "scores,ids,improvements,n_prior = eligible_elites(reward,cost,valid,cfg.num_pi_trajs,cfg.num_elites)",
        "scores,ids = reward.masked_fill(~valid,-torch.inf).topk(cfg.num_elites,dim=1)\n"
        "        improvements = valid.sum(1)\n"
        "        n_prior = valid[:,:cfg.num_pi_trajs].sum(1)",
    )
    source = source[:source.index("    q = math.two_hot_inv")] + (
        "    failed = ~has_elite | ~torch.isfinite(plan).all(-1)\n"
        "    metrics = torch.zeros((len(obs),13),device=obs.device)\n"
        "    return plan,mean,metrics,failed,policy,plan\n"
    )
    namespace = {"torch": torch, "math": planner.math}
    exec(compile(source, str(Path(planner.__file__).resolve()), "exec"), namespace)
    agent._plan_spowl = MethodType(namespace["_plan_spowl"], agent)
    agent.imagine = MethodType(reward_scores, agent)


def evaluate(checkpoint, mode, out, *, smoke=False):
    complete = out / "summary.json"
    if complete.exists():
        return
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    step, arm = state["step"], state["arm"]
    assert state["protocol"] == PROTOCOL and state["v2_settings"] == cut_config()
    assert arm in DIRS and step in (100_000, 200_000)
    configure_device()
    agent, _ = make_v2(arm, fused=False)
    agent.model.load_state_dict(state["model"], strict=True)
    agent.model.requires_grad_(False).eval()
    create_context = None
    if mode != "actor_only":
        sys.path.insert(0, str(assets.PHYS / "stage5_mppi_and_critic_cal"))
        import planner
        create_context = planner.Transition
        agent.partner = assets.frozen_partner(agent.device)
        agent.physical = assets.physical_model(agent.device)
        planner.install(agent, "P1", True, 5)
        if mode == "p1_reward_mppi":
            install_reward_planner(agent, planner)
    cohort = frozen_cohort()
    if smoke:
        cohort = cohort[:16]
    start = perf_counter()
    rows = []
    for offset in range(0, len(cohort), 16):
        path = out / "blocks" / f"{offset:03d}.json"
        if path.exists():
            block = json.loads(path.read_text())
        else:
            block = rollout(agent, mode, cohort[offset:offset+16], offset, create_context)
            if mode == "p1_reward_mppi":
                for row in block:
                    row["plan_acceptance"] = None
            write_json(path, block)
        rows.extend(block)
        print(f"eval {arm} @{step:,} {mode} {len(rows)}/{len(cohort)}", flush=True)
    indexed = {(r["scenario_id"], r["target_track_id"]): r for r in rows}
    keys = [(r["scenario_id"], r["target_track_id"]) for r in cohort]
    assert len(rows) == len(cohort) == len(indexed) and indexed.keys() == set(keys)
    ordered = [indexed[key] for key in keys]
    outside = [r for r in ordered if not r["starts_inside_goal_radius"]]
    assert smoke or len(outside) == 224
    buffer = StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(ordered[0]))
    writer.writeheader()
    writer.writerows(ordered)
    atomic(out / "per_scene.csv", lambda f: f.write(buffer.getvalue().encode()))
    write_json(complete, dict(
        arm=arm, step=step, mode=mode, seed=PROTOCOL["evaluation"]["seed"], smoke=smoke,
        seconds=perf_counter()-start, all=aggregate(ordered), outside=aggregate(outside) if outside else None,
        scenarios=ordered, reward_score="window Reward Head + terminal Reward Q" if mode != "actor_only" else None,
        cost_eligibility=mode == "p1_safe_mppi", action_gate=mode == "p1_safe_mppi",
        native_ddr_library=native_ddr_library(),
    ))
    print(f"{arm} {step} {mode} saved {len(rows)} scenarios", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--mode", choices=MODES, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.smoke and not args.output.resolve().is_relative_to(Path("/tmp/v2_unsat_isolation_smoke")):
        p.error("Smoke evaluation output must be inside /tmp/v2_unsat_isolation_smoke.")
    evaluate(args.checkpoint, args.mode, args.output, smoke=args.smoke)
