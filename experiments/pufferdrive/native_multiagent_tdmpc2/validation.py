import csv
import json
from pathlib import Path

import numpy as np
import torch

from paths import ROOT, STAGES
from mixed_env import MixedBatch, rng_copy
from trips import Trips

KEYS = ("success","collision_rate","offroad_rate","timeout_rate","episode_reward","route_completion","average_speed")

def atomic_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    tmp.replace(path)

def atomic_csv(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)

def summarize(rows):
    outside = [r for r in rows if r["start_goal_distance"] >= 2]
    return dict(scenarios=len(rows), **{key:float(np.mean([r[key] for r in rows])) for key in KEYS},
                successes=sum(int(r["success"]) for r in rows),
                outside_scenarios=len(outside), outside_successes=sum(int(r["success"]) for r in outside),
                outside_success_rate=float(np.mean([r["success"] for r in outside])) if outside else None)

def validation_path(step):
    return ROOT/"evaluations"/f"step-{step:08d}.json"

def ensure_curve():
    rows = []
    for stage in STAGES:
        path = validation_path(stage)
        if path.exists():
            d=json.loads(path.read_text())
            rows.append(dict(ego_steps=stage, **d["metrics"]))
    if rows:
        atomic_csv(ROOT/"learning_curve.csv", rows)

@torch.no_grad()
def evaluate(agent, cfg, network, step):
    ids=json.loads((ROOT/"configs/validation-map-ids.json").read_text())
    if len(ids)!=256 or len(set(ids))!=256:
        raise ValueError("Expected the original ordered, fixed 256 validation scenarios")
    data = []
    native_rng = rng_copy()
    try:
        with torch.random.fork_rng(devices=[0]):
            for offset in range(0,len(ids),cfg.drive_envs):
                group = ids[offset:offset+cfg.drive_envs]
                env = MixedBatch(cfg.drive_validation_dir,len(group),cfg.drive_eval_seed,cfg.drive_workers,
                                 map_ids=group,network=network,evaluation=True)
                try:
                    stats = Trips(env)
                    enabled=np.ones(len(group),dtype=bool)
                    previous=torch.zeros_like(agent.plan_mean)
                    for t in range(env.max_steps):
                        # fixed candidate, policy-prior, terminal-Q and elite draws per group/tick;
                        # the established eval-mode planner omits the final exploration noise.
                        torch.manual_seed(cfg.drive_eval_seed + offset * 1000 + t)
                        actions=agent.act_batch(env.obs,stats.length==0,evaluation=True,previous=previous)
                        _,_,done,truncated=env.step(actions,enabled)
                        stats.observe(env,enabled)
                        for slot in np.flatnonzero(enabled & (done|truncated)):
                            data.append(stats.result(env,slot,done[slot],truncated[slot]))
                        enabled &= ~(done|truncated)
                        if not enabled.any():
                            break
                    if enabled.any():
                        raise RuntimeError(f"Incomplete native validation trip on map {np.array(group)[enabled]}")
                finally:
                    env.close()
    finally:
        rng_copy(native_rng)
    order={m:i for i,m in enumerate(ids)}
    data.sort(key=lambda row:order[row["map_id"]])
    if [r["map_id"] for r in data]!=ids:
        raise ValueError("One target trip per fixed validation scene required")
    metrics=summarize(data)
    target=validation_path(step)
    atomic_csv(target.with_suffix(".csv"),data)
    atomic_json(target,dict(ego_steps=step,evaluation_seed=cfg.drive_eval_seed,metrics=metrics,scenarios=data))
    ensure_curve()
    print(f"Validation {step:,}: {metrics}",flush=True)
