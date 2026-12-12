"""Read-only C_v5 runtime and event-target verification on recovered models and actual replay episodes."""
from pathlib import Path
import argparse
import json
import math
import numpy as np
import torch
from tensordict import TensorDict

from cv5_model import cv4, create_agent
from cv5_replay import BranchReplay, event_starts
from cost_budget import cost_to_go, windows

ROOT = Path(__file__).resolve().parent


def mmap_load(p):
    return torch.load(p, weights_only=False, map_location="cpu", mmap=True)


def trace(path, agent, state):
    fields = state["fields"]
    cap, total = state["capacity"], state["total_rows"]
    floor = max(0, total-state["recent_rows"])
    if state["cost_kind"] != "event":
        raise ValueError("C trace requires branch C event-cost replay")
    # Native labels are real observations and are retained independently of optimizer labels.
    target = None
    sums = []
    for start,length in state["spans"]:
        if start < floor or length <= agent.cfg.horizon:
            continue
        rows = np.arange(start,start+length) % cap
        raw = fields["native_event"][rows]
        stored = fields["cost"][rows]
        onsets = event_starts(raw)
        expected = onsets.ne(0)
        if not torch.equal(stored[1:],expected[1:].float()) or not stored[0].isnan():
            raise RuntimeError(f"Episode at {start} has mislabeled stored cost")
        sums.append(float(windows(cost_to_go(expected[1:].numpy(),agent.cost_discount), agent.cfg.horizon).mean()))
        is_repeat = raw[1:].ne(0) & raw[1:].eq(raw[:-1])
        if target is None and is_repeat.any():
            target = rows, int(torch.where(is_repeat)[0][0])+1
    if target is None:
        raise RuntimeError(f"No recent whole trajectory with continued native contact in {path}")
    idx, repeated_idx = target
    current = TensorDict({k:v[idx] for k,v in fields.items()},batch_size=(len(idx),))
    episode = int(current["episode"][0])
    assert torch.equal(current["episode"],current["episode"][0].expand_as(current["episode"]))
    with (ROOT/"C/logs/episodes.jsonl").open() as stream:
        log = next(json.loads(l) for l in stream if f'"replay_episode": {episode},' in l)
    initial = {"episode":episode, "map_id":log["map_id"], "track_id":log["track_id"],
               "agent_slot":log["agent_slot"],"life_id":log["life_id"], "start_world_step":int(current["collection_world_step"][0])}
    n = len(idx)
    # Choose the first all-valid H=3 window starting on a repeated accident whenever possible.
    horizon = agent.cfg.horizon
    start = min(repeated_idx-1,n-horizon-1)
    window = current[start:start+horizon+1].unsqueeze(1)
    sampler = BranchReplay(agent.cfg, state["recent_rows"], "event",device=agent.device)
    obs, acts, _, packed, _ = sampler._prepare_batch(window)
    term, trunc, cost = packed.split(1,-1)
    with torch.no_grad():
        z_next_real = agent.model.encode(obs[1:],None)
        a_next, _ = agent.model.pi(z_next_real,None)
        target_values = agent.cost_values(z_next_real,a_next,"target_cost_values")
        bootstrapped = cost + agent.cost_discount*(1-term)*target_values
        z = agent.model.encode(obs[0],None)
        path_z = [z]
        for a in acts.unbind(0):
            z = agent.model.next(z,a,None)
            path_z.append(z)
        zs = torch.stack(path_z)
        logits = agent.predictions(zs[:-1],acts,"cost_heads")
        immediate_ce = cv4.ensemble_ce(logits,cost,agent.cfg).mean(0)
        value_logits = agent.predictions(zs[:-1],acts,"cost_values")
        value_ce = cv4.ensemble_ce(value_logits,bootstrapped,agent.cfg).mean(0)
        for x in (immediate_ce,value_ce,bootstrapped):
            assert torch.isfinite(x).all()
    return dict(checkpoint=str(path), replay_next_absolute_row=total, actual_chosen_trajectory=initial,
                includes_initial_placeholder=True, initial_training_cost_placeholder="NaN",
                native_event=current["native_event"].tolist(), learner_event=current["event"].tolist(),
                stored_training_cost=[None]+current["cost"][1:].tolist(), selected_first_repeat_row=repeated_idx,
                cost_kind=state["cost_kind"], audit_actor_next_action_seed=1,
                sampled_trajectory_row_indices=list(range(start+1,start+1+horizon)),
                cost_head_targets=cost.flatten().tolist(), cost_head_mean_ce_per_transition=immediate_ce.flatten().tolist(),
                target_cost_values=target_values.flatten().tolist(), terminated=term.flatten().tolist(), truncated=trunc.flatten().tolist(),
                cost_value_bellman_targets=bootstrapped.flatten().tolist(), cost_value_mean_ce_per_transition=value_ce.flatten().tolist(),
                empirical_full_recent_pool=dict(c_emp_from_native_onsets=float(np.mean(sums)),
                                               eligible_complete_episodes=len(sums)))


def one(branch):
    v4 = branch == "C_v4"
    directory = ROOT.parent/"C_v4" if v4 else ROOT/branch
    resume = directory/"checkpoints/resume.pt"
    source = mmap_load(resume)
    recorded = json.loads((directory/"configs/resolved.json").read_text())
    sp = source["spec"]
    reward, cost = sp["reward_discount"],sp["cost_discount"]
    cv4.base.enforce_strict_fp32(1, label=f"read_only_runtime/{branch}")
    if v4:
        agent,cfg,_=cv4.create_agent(source["native_layout"], compile_flag=False,seed=1)
    else:
        agent,cfg,_=create_agent(source["native_layout"],compile_flag=False,seed=1,reward_discount=reward,cost_discount=cost)
    agent.load(source)
    agent.scale.load_state_dict(source["scale"])
    agent.model.eval().requires_grad_(False)
    runtime = {"reward":float(agent.discount),"cost":float(agent.cost_discount)}
    expected = {"reward":.95 if v4 else .99,"cost":.997}
    if expected != runtime:raise RuntimeError((branch,expected,runtime))
    replay = source["replay"]
    active = BranchReplay(cfg,replay["recent_rows"],'frame' if v4 else sp['cost_kind'])
    assert active.capacity == replay["capacity"] == 1_000_000
    if not v4:
        assert source["effective_discounts"] == recorded["effective_discounts"] == runtime
        assert source["branch"] == branch
    result=dict(experiment=branch,checkpoint=str(resume),updates=source["gradient_updates"],
                training_world_steps=source["training_world_steps"],original_reward_discount=sp["reward_discount"],
                training_runtime=source.get("effective_discounts"),training_runtime_log=recorded.get("effective_discounts"),
                reloaded_policy_actual=runtime,actual_replay_capacity_training=int(replay["capacity"]),
                constructed_replay_capacity_reload=active.capacity,
                occupied_storage_rows=replay["fields"]["obs"].shape[0] if replay["total_rows"] else 0,
                actual_replay_total_rows=int(replay["total_rows"]), seed=cfg.seed,
                training_runtime_source=("historical spec and read-only exact code reload" if v4 else "production agent live values persisted in checkpoint and resolved config"),
                production_paths={"reward_Q":"CV4Learner._update_world_model_only: agent.discount",
                                  "reward_MPPI":"BatchedTDMPC2._plan_batch -> TDMPC2._estimate_value: self.discount",
                                  "safe_MPPI":"SafePlanning.imagine: self.discount and self.cost_discount"})
    if branch == "C":
        t = trace(resume,agent,replay)
        last=source["recent_empirical_cost"]
        assert math.isclose(t["empirical_full_recent_pool"]["c_emp_from_native_onsets"],last["c_emp"],abs_tol=1e-10)
        cal=source["calibration_100k"];k=source["gradient_updates"]
        info=source["last_metrics"]; pid=source["learner"]["safety_course"]["controller"]
        d=cal["c_emp"]*(1-.5*(k-100000)/4900000)
        assert math.isclose(info["d_k"],d,rel_tol=1e-6)
        assert math.isclose(info["cost_batch"],info["policy_predicted_cost"],rel_tol=1e-6)
        assert math.isclose(pid["last_d_k"],d,rel_tol=1e-12)
        assert math.isclose(pid["last_e"],pid["ema_cost"]-d,rel_tol=1e-10)
        t.update(empirical_logged=last,calibration_100k_actual=cal,
                 actor_pid_at_final_update={j:info[j] for j in ("lambda_eff","lambda_pid","beta","ema_cost","d_k","cost_batch","policy_predicted_cost","e","I","D")},
                 pid_training_recipe="mean online CostValue on sampled policy actions -> EMA -> error vs scheduled empirical budget -> clipped PID -> beta*lambda")
        result["event_cost_to_pid"]=t
    return result


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--branches",nargs="+",choices=["C_v4","prefix","B","A","C"],default=["C_v4","prefix","B","A","C"])
    args=ap.parse_args()
    evidence={key:one(key) for key in args.branches}
    f=ROOT/"reports"/("verified_training_runtime.json" if len(evidence)==5 else "runtime_"+"-".join(evidence)+".json")
    cv4.base.atomic_write_json(f,evidence)
    for branch, item in evidence.items():
        print(branch, "actual reward/cost discount", item["reloaded_policy_actual"],
              "capacity",item["actual_replay_capacity_training"],"checkpoint step",item["updates"],flush=True)
    if "C" in evidence:
        t = evidence["C"]["event_cost_to_pid"]
        print("C first-life identity:", json.dumps(t["actual_chosen_trajectory"]),flush=True)
        print("C raw native event:", json.dumps(t["native_event"]),flush=True)
        print("C stored learning cost:", json.dumps(t["stored_training_cost"]),flush=True)
        print("C H=3 CostHead labels:",t["cost_head_targets"],
              "CostValue bootstrapped labels:",t["cost_value_bellman_targets"],flush=True)
    print(f)
