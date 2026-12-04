"""Assemble the four probes and their denominators from the measured replay/forks."""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
RAW = ROOT/"raw"


def read(name):
    return json.loads((ROOT/name).read_text())


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def main():
    verification, replay, forward, branches = (read(p) for p in
        ("verification.json","replay.json","forward.json","branches.json"))
    step = np.load(RAW/"step_predictions.npz")
    goal = step["goal"]
    for tag in ("collision","offroad"):
        mask = step[tag] & ~goal
        called = step["p_goal"][mask] > .5
        forward["heads"].setdefault("accident_without_goal",{})[tag] = dict(
            n=int(mask.sum()),true_ddr=float(step["reward"][mask].mean(dtype=np.float64)),
            predicted_ddr=float(step["predicted_reward"][mask].mean(dtype=np.float64)),
            mae=float(np.abs(step["reward"][mask]-step["predicted_reward"][mask]).mean(dtype=np.float64)),
            mean_probability=float(step["p_goal"][mask].mean(dtype=np.float64)),false_calls=int(called.sum()),
            fpr=float(called.mean()),same_frame_goals=int((step[tag]&goal).sum()))
    # Compare each side of the planning decomposition to the corresponding realized part
    # of the same recorded receding-horizon rollout, without bootstrapping at time limits.
    g3 = np.zeros(len(goal),float)
    last3 = np.zeros(len(goal),bool)
    for mid in np.unique(step["map_id"]):
        ix = np.flatnonzero(step["map_id"]==mid)
        assert np.array_equal(step["tick"][ix],np.arange(len(ix)))
        for j in range(3):
            length=len(ix)-j
            if length>0:g3[ix[:length]]+=.95**j*step["reward"][ix[j:]].astype(float)
        last3[ix[-2:]]=True
    masks=dict(all=np.ones(len(goal),bool),pre_collision=step["critical_collision"],pre_offroad=step["critical_offroad"],
               ppo_clean_td_incident=step["subset"],archived_ppo_clean_td_incident=step["historical_subset"])
    for k,mask in masks.items():
        p=forward["planner"][k]
        near=float(g3[mask].mean())
        tail=float((step["true_return"][mask]-g3[mask]).mean())
        p.update(realized_first_3_mean=near,realized_discounted_tail_mean=tail,
                 first_3_mean_bias=p["gated_reward_mean"]-near,
                 discounted_tail_mean_bias=p["gated_terminal_value_mean"]-tail,
                 fewer_than_3_real_steps=int((mask&last3).sum()))
    data=rows(RAW/"branch_results.csv")
    assert len(data)==800 and len({(r["state_id"],r["action"]) for r in data})==800
    assert sum(g["sampled"] for g in branches["groups"].values())==200
    assert len(set(step["map_id"]))==256 and len(step["tick"])==replay["steps"]
    result = dict(verification=verification, replay=replay,
        protocol=dict(td="native_multiagent_ddr_v1/checkpoints/10m/final.pt",ppo_reference="native_multiagent_ppo_ddr_v1_10m/checkpoints/final.pt",
            background="original frozen continuous PPO, 2,000,158,720 agent steps, per-vehicle tanh(mean) and recurrent state",
            target_ppo="target PPO follows successive pre-action observations on the TD trajectory with its own LSTM state",
            evaluation="256 original map IDs, original target and initial configuration, seed 20261119, 16 lanes per group, CUDA graph capture disabled",
            reward="Original native post-motion/pre-respawn target DDR-v1, all 29 parameter values unchanged",
            labels="Native reached == terminated on every step. Accident flags are independent of goal; FPR denominators exclude goals.",
            head_prediction="Pre-action observation and actual MPPI command. Reward is two_hot_inv(Reward(z,a)); termination is sigmoid of the head logits on Dynamics(z,a).",
            danger="One to three actions before an incident onset, including the action that triggers it (lead=1); prior state and intervening steps are clear of observed accidents; deduplicate within type/scene/tick.",
            world="All complete within-trip action triples. Danger windows first hit their named incident on action 3. Normal windows are free of incidents and goals. Truth is the detached original encoder of the actual next observation. MSE is the per-dimension mean on the 512-dimensional SimNorm latent.",
            branch="Uniform sampling without replacement among non-reversing states (official signed speed >= 0); heads 0 and 1, mean after individual two-hot inversion. Brake [-1, MPPI steer] = -4 m/s2. Only first action changed. Replan from step 2 using the same TD-MPC2 10M eval MPPI, same warm-start, original lane and tick seed. Five actions maximum, stop on true goal or time limit. Count any collision/offroad in those actions. Undiscounted tail omitted in each short return.",
            snapshots="Native state, real agent buffers, background LSTM, target DDR lifecycle state and native RNG restored for every alternative. Compare unchanged MPPI branch against original observations/rewards/termination at each forked step.",
            planner="Selected final elite, original last-iteration terminal policy draw and sampled Q-head pair. Estimated reward is gated by earlier predicted terminations. Terminal gate is binary: no predicted probability >0.5 in the three model steps. J versus the realized subsequent receding-horizon MPPI DDR reward through native goal or time limit; zero tail beyond observed trip. All aggregates weight individual target steps.",
            sources_for_reuse=["diagnose_world_model_critic/world_replay.py:danger_masks,corr",
                               "diagnose_world_model_critic/planner_trace.py:selected final elite, exact value-minus-bootstrap decomposition",
                               "native_multiagent_tdmpc2/diagnostics/low_speed_1m/diag_env.py:DiagnoseBatch.capture_slot,restore_slot"]),
        heads=forward["heads"],world=forward["world"],critic=branches,planner=forward["planner"],subset_details=forward["subset_details"],
        raw=dict(replays="raw/replay-000.npz ... replay-240.npz (offset increments of 16)",
                 lengths="Use length[lane]; obs[lane,0:length+1] includes the captured outgoing final observation.",
                 planner_values_columns=["gated_h3_reward","hard_survival_gate","original_terminal_Q","gated_discounted_terminal_Q","J"],
                 step_predictions="raw/step_predictions.npz", branch_states="raw/branch_states.csv", branches="raw/branch_results.csv",
                 scene_results="replay_scenes.csv"))
    dst=ROOT/"probes.json"
    temp=dst.with_suffix(".tmp")
    temp.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
    temp.replace(dst)
    print("Saved",dst,flush=True)

if __name__=="__main__":
    main()
