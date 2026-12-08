"""One isolated evaluation process. Never opens historical outputs for writes."""
import argparse
import csv
from io import StringIO
from time import perf_counter

import numpy as np
import torch

from shared import OUT, ROOT, EVAL_SEED, assets, atomic, cohort, load_agent, read, unchanged, write_json
from common_v2 import configure_device
from evaluate_stage8 import aggregate
from lifecycle05 import LifecycleBatch
from replay4 import history_np
from trips import Trips
from planner_ablation import FIELDS, SAFE_VARIANTS, install_safe, install_cross, choose


@torch.no_grad()
def rollout(agent, mode, group, offset, transition, *, record_states=False):
    cfg = agent.cfg
    env = LifecycleBatch(cfg.drive_validation_dir, len(group), EVAL_SEED, cfg.drive_workers,
                         map_ids=[row["map_id"] for row in group], evaluation=True)
    try:
        with unchanged((env.network,)):
            trips = Trips(env)
            active = np.ones(env.size, dtype=bool)
            prior = np.zeros((env.size, 2), dtype=np.float32)
            obs_before = env.obs.copy()
            warm = torch.zeros((cfg.horizon, env.size, 2), device=agent.device)
            accum = np.zeros((env.size, 4), dtype=np.float64)
            traces = [[] for _ in group]
            observations = [[] for _ in group]
            results = [None] * env.size
            for lane, row in enumerate(group):
                assert all(env.identity(lane)[k] == row[k] for k in ("map_id", "scenario_id", "target_track_id"))
                assert abs(trips.origins[lane]["start_goal_distance"] - row["start_goal_distance"]) < 1e-4
            for tick in range(env.max_steps):
                torch.manual_seed(EVAL_SEED + 1000 * offset + tick)
                assert env.first_lifecycle[active].all()
                x = torch.as_tensor(env.obs, device=agent.device)
                first = torch.as_tensor(trips.length == 0, device=agent.device)
                telemetry = iterations = None
                if mode == "actor_only":
                    _, pi = agent.model.pi(agent.model.encode(x, None), None)
                    action = pi["mean"]
                    accept = np.zeros(env.size)
                    numeric = ~torch.isfinite(action).all(-1)
                else:
                    hist, has = history_np(obs_before, env.obs, prior, active & (trips.length > 0))
                    h, m = [torch.as_tensor(v, device=agent.device) for v in (hist, has)]
                    agent.context = transition(agent, agent.partner, "P1", x, h, m,
                                               torch.as_tensor(prior, device=agent.device), ~first)
                    action, next_warm, tele, failed, policy, plan = agent._plan_spowl(x, first, warm, True)
                    warm = torch.where(torch.isfinite(next_warm), next_warm, 0.)
                    numeric = failed | ~torch.isfinite(action).all(-1)
                    if mode in SAFE_VARIANTS:
                        telemetry = agent.gate_rows.cpu().numpy()
                        iterations = agent.iteration_rows.cpu().numpy()
                        accept = telemetry[:, FIELDS.index("accepted")]
                    else:
                        accept = tele[:, 8].cpu().numpy()
                    action = torch.where(numeric[:, None], policy, action)
                    if telemetry is not None:
                        raw_plan, raw_policy = plan.cpu().numpy(), policy.cpu().numpy()
                action = torch.where(torch.isfinite(action).all(-1, keepdim=True), action, 0.)
                obs_before = env.obs.copy()
                prior = action.cpu().numpy().copy()
                assert np.isfinite(prior[active]).all()
                _, reward, term, trunc = env.step(prior, active)
                reward = reward.copy()
                trips.observe(env, active)
                events = env.stats["event"]
                event = np.isin(events, [1, 2])
                accum[active] += np.stack((event, event * agent.cost_discount**tick, reward, accept), 1)[active]
                for lane in np.flatnonzero(active):
                    row = dict(action=prior[lane].tolist(), event=int(events[lane]), ddr=float(reward[lane]),
                               numerical_recovery=bool(numeric[lane]))
                    if telemetry is not None:
                        row.update({k: float(v) if np.isfinite(v) else None
                                    for k, v in zip(FIELDS, telemetry[lane], strict=True)})
                        row["iterations"] = iterations[:, lane].astype(int).tolist()
                        row["proposal"] = raw_plan[lane].tolist() if np.isfinite(raw_plan[lane]).all() else None
                        row["actor_action"] = raw_policy[lane].tolist() if np.isfinite(raw_policy[lane]).all() else None
                    traces[lane].append(row)
                    if record_states:
                        observations[lane].append(obs_before[lane])
                for lane in np.flatnonzero(active & (term | trunc)):
                    r = trips.result(env, lane, term[lane], trunc[lane])
                    r.update(episode_cost=int(accum[lane, 0]), discounted_episode_cost=float(accum[lane, 1]),
                             ddr_episode_return=float(accum[lane, 2]),
                             plan_acceptance=float(accum[lane, 3] / trips.length[lane]) if mode in SAFE_VARIANTS else None,
                             safe_success=bool(r["success"] and not (r["collision_rate"] or r["offroad_rate"])))
                    results[lane] = r
                active &= ~(term | trunc)
                if not active.any():
                    break
            assert not active.any() and all(r is not None for r in results)
            return results, traces, observations
    finally:
        env.close()


def unit_cases():
    good = torch.ones(5, dtype=torch.bool)
    plan = torch.full((5, 2), .3)
    plan[-1] = float("nan")
    policy = torch.full_like(plan, -.2)
    policy[-1] = float("inf")
    actions = torch.full((5, 5, 3, 2), .6)
    actions[:, :, 1] = float("nan")
    costs = torch.tensor([[2., -1., 1.]]).expand(5, -1)
    q_bad = torch.tensor([0, 1, 0, 1, 0], dtype=torch.bool)
    c_bad = torch.tensor([0, 0, 1, 1, 0], dtype=torch.bool)
    finite = good.clone()
    finite[-1] = False
    accepted = ~(q_bad | c_bad) & finite
    for mode, expected in zip(SAFE_VARIANTS, ([0,1,1,1,3], [0,0,0,0,3], [0,1,2,2,3]), strict=True):
        action = torch.where(accepted[:, None], plan, policy)
        result, decision, numeric, cost = choose(mode, plan, policy, action, accepted, finite,
            q_bad, c_bad, actions, costs, good[:, None].expand(-1, 3))
        assert decision.tolist() == expected and bool(numeric[-1])
        assert torch.isfinite(result).all() and (cost == 1).all()


def evaluate(arm, step, mode, prior_arm, *, smoke, record_states):
    suffix = f"cross_{prior_arm}{arm}" if prior_arm else mode
    out = OUT / ("smoke" if smoke else "evaluations") / str(step) / f"{arm}_{suffix}"
    done = out / "summary.json"
    if done.is_file():
        return
    configure_device()
    agent = load_agent(arm, step)
    modules = [agent.model, agent.partner, agent.phys]
    transition = None
    if mode != "actor_only":
        import sys
        sys.path.insert(0, str(assets.PHYS / "stage5_mppi_and_critic_cal"))
        import planner
        from evaluate_v2 import install_reward_planner

        transition = planner.Transition
        agent.physical = agent.phys
        planner.install(agent, "P1", True, 5)
        if prior_arm:
            assert mode == "p1_reward_mppi"
            b = agent if arm == "B" else load_agent("B", step)
            prior = (agent if prior_arm == arm else
                     b if prior_arm == "B" else load_agent("C", step))
            modules.extend((prior.model, b.model))
            install_cross(agent, planner, prior, b)
        elif mode == "p1_reward_mppi":
            install_reward_planner(agent, planner)
        else:
            install_safe(agent, planner, mode)
    group_all = cohort()
    if smoke:
        group_all = group_all[:2]
    start = perf_counter()
    merged = []
    with unchanged(modules):
        for start_row in range(0, len(group_all), 16):
            group = group_all[start_row:start_row + 16]
            base = out / "blocks" / f"{start_row:03d}"
            summary = base.with_suffix(".json")
            trajectory = base.with_suffix(".npz")
            if summary.exists():
                block = read(summary)
                assert not record_states or trajectory.exists()
            else:
                block, history, observations = rollout(agent, mode, group, start_row, transition,
                                                       record_states=record_states)
                if record_states:
                    atomic(trajectory, lambda f: np.savez(f, **{f"lane{i}": np.asarray(row)
                                                               for i, row in enumerate(observations)}))
                write_json(base.with_suffix(".trace.json"), history)
                write_json(summary, block)
            merged.extend(block)
            print(f"{step} {arm} {suffix} {len(merged)}/{len(group_all)}", flush=True)
    assert [(r["scenario_id"], r["target_track_id"]) for r in merged] == [
        (r["scenario_id"], r["target_track_id"]) for r in group_all]
    outside = [r for r in merged if not r["starts_inside_goal_radius"]]
    assert smoke or len(outside) == 224
    buffer = StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(merged[0]))
    writer.writeheader()
    writer.writerows(merged)
    atomic(out / "per_scene.csv", lambda f: f.write(buffer.getvalue().encode()))
    write_json(done, dict(step=step, arm=arm, mode=mode, prior=prior_arm,
               terminal="B" if prior_arm else "same as value",
               seed=EVAL_SEED, smoke=smoke, unchanged=True, seconds=perf_counter()-start,
               all=aggregate(merged), outside=aggregate(outside) if outside else None, scenarios=merged))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=("B", "C"))
    parser.add_argument("step", type=int, choices=(100000, 150000))
    parser.add_argument("mode", choices=("actor_only", "p1_reward_mppi", *SAFE_VARIANTS))
    parser.add_argument("--prior", choices=("B", "C"))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--record-states", action="store_true")
    args = parser.parse_args()
    unit_cases()
    evaluate(args.arm, args.step, args.mode, args.prior, smoke=args.smoke, record_states=args.record_states)
