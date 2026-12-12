"""Closed-loop comparative evaluation on the C_v4 first-life protocol."""
import argparse
import csv
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np

ROOT = Path(__file__).resolve().parent
SELFPLAY = ROOT.parent
sys.path.insert(0, str(SELFPLAY))
from C_v4.evaluate import BASE_FIELDS, MODES as NATIVE_MODES, first_life, summarize

MODES = {**NATIVE_MODES, "target_ppo": ("target_default", "target_ppo"),
         "all_ppo": ("default", "all_ppo")}


class RecurrentFleet:
    """One official frozen deterministic PPO, with memory indexed by (scene, slot)."""

    def __init__(self, network, env):
        import torch
        self.net = network
        self.device = next(network.parameters()).device
        self.h = torch.zeros(env.size, env.cap, network.hidden_size, device=self.device)
        self.c = torch.zeros_like(self.h)

    def actions(self, obs, mask):
        import torch
        if obs.shape[-1] != 1121:
            raise ValueError("The official PPO expects 1121 native features")
        scene, slot = np.nonzero(mask)
        i, j = (torch.as_tensor(x, device=self.device) for x in (scene, slot))
        state = {"lstm_h": self.h[i, j], "lstm_c": self.c[i, j]}
        with torch.inference_mode():
            distribution, _ = self.net.forward_eval(torch.as_tensor(obs[mask], device=self.device), state)
            self.h[i, j], self.c[i, j] = state["lstm_h"], state["lstm_c"]
            return distribution.mean.tanh().cpu().numpy()

    def reset(self, boundaries):
        import torch
        mask = torch.as_tensor(boundaries, device=self.device)
        self.h[mask] = 0
        self.c[mask] = 0


def load_policy(checkpoint, step, planner):
    import torch
    from C_v4.model import create_agent as cv4_agent
    from common_sp import EVAL_SEED
    saved = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=False)
    experiment = saved["experiment"]
    spec = saved["spec"]
    if saved["gradient_updates"] != step:
        raise ValueError(f"Checkpoint step mismatch {step} vs {saved['gradient_updates']}")
    compiled = planner in ("reward_mppi", "full_spowl")
    if experiment == "C_v4":
        agent, cfg, _ = cv4_agent(saved["native_layout"], seed=EVAL_SEED, compile_flag=compiled)
    elif experiment == "C_v5":
        from cv5_model import create_agent
        agent, cfg, _ = create_agent(saved["native_layout"], seed=EVAL_SEED, compile_flag=compiled,
                                     reward_discount=spec["reward_discount"], cost_discount=spec["cost_discount"])
    else:
        raise ValueError(f"Unsupported experiment {experiment}")
    agent.load(saved)
    agent.scale.load_state_dict(saved["scale"])
    expected = .95 if experiment == "C_v4" else .99
    if not (np.isclose(float(agent.discount), expected) and np.isclose(float(agent.cost_discount), .997)):
        raise ValueError(f"Incorrect evaluation discounts: {agent.discount}, {agent.cost_discount}")
    budget = float(saved["cost_limit"])
    if planner == "full_spowl":
        if not np.isfinite(budget) or budget < 0:
            raise ValueError(f"Invalid safety budget {budget}")
        agent.model.cost_limit.fill_(budget)
        agent.safe["cost_limit"] = budget
    agent.model.eval()
    return agent, cfg, budget, spec.get("cost_kind", "frame")


def run(checkpoint, step, mode, output, map_manifest=None):
    import torch
    from common_sp import EVAL_SEED, VAL_MAP_IDS_PATH, atomic_write_json, enforce_strict_fp32, ensure_cache_env
    from cv5_env import CV5Env
    from gate_probe import GateProbe
    from C_v4.model import policy_actions
    from mixed_env import frozen_policy, PPO_CHECKPOINT, PPO_RECORD
    from spowl_agent import TELEMETRY
    ensure_cache_env()
    out = output / str(step)
    out.mkdir(parents=True, exist_ok=True)
    dest = out / (mode + ".json")
    all_csv = out / (mode + "_all_vehicles.csv")
    targets_csv = out / (mode + "_targets.csv")
    if map_manifest is not None:
        m = json.loads(map_manifest.read_text())
        if not m["available"]:
            raise ValueError("Independent dataset unavailable")
        maps = m["map_ids"]
        expected_scenarios = {r["map_id"]:(r["scenario_id"],int(r["target_track_id"])) for r in m["scenes"]}
    else:
        maps = json.loads(VAL_MAP_IDS_PATH.read_text())
        expected_scenarios = None
    if len(maps) != 256 or len(set(maps)) != 256:
        raise ValueError("Expected 256 distinct evaluation scenes")
    gate_path = out / "target_safe_mppi_gate_probe.json"
    with_probe = mode == "target_safe_mppi" and map_manifest is None
    probe_only = False
    if dest.exists() and all_csv.exists() and targets_csv.exists():
        previous = json.loads(dest.read_text())
        archived_actor = (mode == "default_actor" and step == 200000
                          and out == ROOT / "baseline/evaluations/200000"
                          and checkpoint == (ROOT.parent / "C_v4/checkpoints/step-00200000.pt").resolve())
        previous_maps = previous.get("map_ids")
        if archived_actor and previous_maps is None:
            with targets_csv.open(newline="") as f:
                previous_maps = [int(row["map_id"]) for row in csv.DictReader(f)]
        if (previous.get("checkpoint") != str(checkpoint) or previous_maps != maps
                or previous.get("mode") != mode or previous.get("checkpoint_updates") != step
                or previous.get("evaluation_seed") != EVAL_SEED):
            raise ValueError(f"Another evaluation already owns {dest}")
        if not with_probe or gate_path.exists():
            return
        probe_only = True
    cm, planner = MODES[mode]
    precision = enforce_strict_fp32(EVAL_SEED, label=f"C_v5/eval/{step}/{mode}")
    start = monotonic()
    agent, cfg, budget, cost_kind = load_policy(checkpoint, step, planner)
    ppo = None
    probe = GateProbe(maps[:cfg.drive_envs]) if with_probe else None
    rows, decisions = [], []
    plan_seconds, plan_calls, plan_choices = 0., 0, 0
    for offset in range(0, len(maps), cfg.drive_envs):
        group = maps[offset:offset+cfg.drive_envs]
        env = CV5Env(cfg.drive_validation_dir, len(group), EVAL_SEED, cfg.drive_workers,
                     map_ids=group, evaluation=True, condition_mode=cm)
        try:
            if env.width != 1121 or env.actor_observations().shape[-1] != 1124:
                raise ValueError("Native and conditioned observation layouts differ from training")
            recurrent = None
            if planner in ("target_ppo", "all_ppo"):
                if ppo is None:
                    ppo = frozen_policy(env.envs[0])
                recurrent = RecurrentFleet(ppo, env)
            active = env.active_mask.astype(bool).copy()
            current = active.copy()
            condition = env.conditions.copy()
            identities = {(i,s): env.slot_identity(i,s) for i,s in zip(*np.nonzero(active))}
            if expected_scenarios and any(
                expected_scenarios[row["map_id"]] != (row["scenario_id"],int(row["track_id"]))
                for row in identities.values() if row["is_target"]
            ):
                raise ValueError("Scene and target track do not match frozen independent manifest")
            dt = float(env.cfg["dt"])
            lens = np.zeros_like(active, dtype=np.int32)
            cells = np.empty((env.max_steps, *active.shape, len(BASE_FIELDS)), dtype=np.float32)
            components = {}
            first = np.ones(env.size, dtype=bool)
            lane = np.arange(env.size)
            target = np.zeros_like(active)
            target[lane, env.targets] = True
            prior_cost_frames = np.zeros(env.size, dtype=int)
            agent.plan_mean.zero_()
            for tick in range(env.max_steps):
                lanes = current.any(axis=1)
                if not lanes.any():
                    break
                torch.manual_seed(EVAL_SEED + offset * 1000 + tick)
                acted = active & lanes[:,None]
                packed = env.actor_observations()
                actions = np.zeros((*active.shape, 2), np.float32)
                actor_mask = acted.copy()
                if planner in ("full_spowl", "reward_mppi"):
                    actor_mask &= ~target
                    tracked = current[lane, env.targets]
                    t0 = monotonic()
                    acts, mean, stats, bad, extra = agent.step_actions(packed[lane,env.targets], first, mode=planner, evaluation=True)
                    plan_seconds += monotonic()-t0
                    plan_calls += 1
                    plan_choices += int(tracked.sum())
                    if bad[lanes].any():
                        raise FloatingPointError("Nonfinite target planner action")
                    agent.plan_mean.copy_(mean)
                    actions[lane,env.targets] = acts
                    if planner == "full_spowl" and tracked.any():
                        decisions.append(stats[tracked])
                        if probe is not None and offset == 0:
                            probe.collect(env,tracked,tick,extra[0].cpu().numpy(),extra[1].cpu().numpy(),
                                          stats[:,TELEMETRY.index("plan_rejected")].astype(bool),prior_cost_frames,env.conditions)
                elif recurrent is not None:
                    controlled = acted if planner == "all_ppo" else (acted & target)
                    actor_mask &= ~controlled
                    actions[controlled] = recurrent.actions(env.obs_all, controlled)
                if actor_mask.any():
                    actions[actor_mask] = policy_actions(agent, packed[actor_mask], deterministic=True)
                if not np.isfinite(actions[acted]).all():
                    raise FloatingPointError("Nonfinite action")
                o = env.step_all_agents(actions, lanes)
                if probe is not None and offset == 0:
                    probe.capture_executed_step(env,actions,lanes,o)
                prior_cost_frames += (o["events"][lane,env.targets] != 0) & current[lane,env.targets]
                k, native = o["kinematics"], env.components
                boundaries = o["terminated"] | o["truncated"]
                if recurrent is not None:
                    recurrent.reset(boundaries | o["scene_reset"][:,None])
                first = boundaries[lane,env.targets].copy()
                cells[tick] = np.stack([k["goal_distance_m"], k["distance_m"], env.stats_all["speed"], o["events"],
                    o["reached"], o["terminated"], o["truncated"], o["rewards_ddr_v1"], o["rewards_ddr_v2"],
                    o["rewards_ddr"], o["native_reward"], k["lead_gap_m"], native[...,env.ix["comfort_cost"]],
                    native[...,env.ix["risk_cost"]], native[...,env.ix["threat"]], abs(native[...,env.ix["longitudinal_jerk"]]),
                    abs(native[...,env.ix["steering_change"]]), native[...,env.ix["ttc_capped_s"]],
                    env.stats_all["time_limit"]], axis=-1)
                for name, value in o["reward_terms"].items():
                    if name not in components:
                        components[name] = np.zeros(active.shape, np.float64)
                    components[name][current] += value[current]
                lens[current] += 1
                current &= ~boundaries
            if current.any():
                raise ValueError("Unclosed first lifecycle")
            for (i,s), ident in identities.items():
                row = first_life(ident, condition[i,s], cells[:lens[i,s],i,s].astype(np.float64), dt)
                row.update({"component_"+key: float(v[i,s]) for key,v in components.items()})
                rows.append(row)
        finally:
            env.close()
        print(f"{mode} {offset+len(group)}/{len(maps)} scenes, {len(rows)} cars", flush=True)
        if probe_only:
            atomic_write_json(gate_path, probe.score(agent,cfg,CV5Env,EVAL_SEED,cm))
            return
    targets = [r for r in rows if r["is_target"]]
    outside = [r for r in rows if not r["starts_inside_goal_radius"]]
    tout = [r for r in targets if not r["starts_inside_goal_radius"]]
    if len(targets) != len(maps) or len({(r["scenario_id"],r["track_id"]) for r in rows}) != len(rows):
        raise ValueError("Unpaired fixed scenes or repeated track identifiers")
    if map_manifest is None and (len(rows),len(targets),len(tout)) != (1802,256,224):
        raise ValueError("Original validation denominator changed")
    def summary(population):
        result = summarize(population)
        for event in ("collision","offroad"):
            count = result[event+"_events"]
            result[event+"_mean_duration_frames"] = result[event+"_frames"]/count if count else None
        return result
    data = dict(step=step, checkpoint_updates=step, checkpoint=str(checkpoint), mode=mode, evaluation_seed=EVAL_SEED,
                map_ids=maps, map_manifest=str(map_manifest or VAL_MAP_IDS_PATH), precision=precision,
                checkpoint_cost_budget=budget, training_cost_kind=cost_kind, reward_discount=float(agent.discount),
                cost_discount=float(agent.cost_discount), policy=planner, condition_mode=cm,
                ppo_checkpoint=str(PPO_CHECKPOINT) if ppo is not None else None,
                ppo_agent_steps=PPO_RECORD["agent_steps"] if ppo is not None else None,
                elapsed_seconds=monotonic()-start,
                all_agents=summary(rows), all_outside=summary(outside), target_all=summary(targets),
                target_outside=summary(tout), planning={})
    if plan_calls:
        data["planning"].update(batched_calls=plan_calls, choices=plan_choices, elapsed_seconds=plan_seconds,
                                mean_batch_ms=1000*plan_seconds/plan_calls)
    if decisions:
        arr = np.concatenate(decisions)
        data["planning"].update({n: float(np.nanmean(arr[:,i])) if np.isfinite(arr[:,i]).any() else None
                                 for i,n in enumerate(TELEMETRY)})
    with TemporaryDirectory(dir=out) as temp:
        for name, population in ((all_csv, rows), (targets_csv, targets)):
            path = Path(temp)/name.name
            with path.open("w",newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(population[0]))
                writer.writeheader()
                writer.writerows(population)
            path.replace(name)
        atomic_write_json(dest, data)
    if probe is not None:
        atomic_write_json(gate_path, probe.score(agent,cfg,CV5Env,EVAL_SEED,cm))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--checkpoint", type=Path, required=True)
    cli.add_argument("--step", type=int, required=True)
    cli.add_argument("--mode", choices=sorted(MODES), required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--map-manifest", type=Path)
    args = cli.parse_args()
    run(args.checkpoint.resolve(), args.step, args.mode, args.output.resolve(),
        args.map_manifest.resolve() if args.map_manifest else None)
