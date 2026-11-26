"""Collect native validation metrics and evaluate the latest sparse run if needed."""
import csv
import os
import shutil
from unittest.mock import patch

import torch
from omegaconf import OmegaConf
from protocol_native import (DDR, ENV, MAPS, MILESTONES, NATIVE, ROOT, STEPS, atomic_csv, atomic_json,
                             initialize, load, read, reference_identity)
import validation
from common.parser import cfg_to_dataclass
from trainer.pufferdrive import BatchedTDMPC2


def measured(path, reference):
    record=read(path)
    if record["evaluation_seed"]!=ENV["drive_eval_seed"] or reference_identity(record["scenarios"])!=reference:
        raise ValueError(f"Different fixed targets or evaluation seed in {path}")
    with path.with_suffix(".csv").open(newline="") as stream:
        rows=list(csv.DictReader(stream))
    csv_identity=[(int(r["map_id"]),r["scenario_id"],int(r["target_track_id"]),float(r["start_goal_distance"])) for r in rows]
    if csv_identity!=reference:
        raise ValueError(f"CSV differs from the fixed validation targets in {path}")
    outside=[r for r in rows if float(r["start_goal_distance"])>=2.]
    clean=[r for r in rows if r["success"]=="True" and r["collision_rate"]=="False" and r["offroad_rate"]=="False"]
    metrics=record["metrics"]
    if (len(rows),len(outside),sum(r["success"]=="True" for r in rows),sum(r["success"]=="True" for r in outside))!=(
            256,224,metrics["successes"],metrics["outside_successes"]):
        raise ValueError(f"Inconsistent per-target native rates in {path}")
    return dict(**{k:metrics[k] for k in ("scenarios","outside_scenarios","successes","outside_successes","success",
                 "outside_success_rate","collision_rate","offroad_rate","episode_reward","timeout_rate","route_completion","average_speed")},
                clean_successes=len(clean),outside_clean_successes=sum(float(r["start_goal_distance"])>=2 for r in clean))


def sparse_reference():
    weights=sorted((NATIVE/"checkpoints").glob("step-*.pt"),reverse=True)
    path=weights[0];step=int(path.stem.split("-")[-1])
    latest=NATIVE/"checkpoints/resume/latest.pt"
    snapshot=None
    if latest.is_file():
        saved=load(latest)
        if saved["step"]>step:
            path=latest;step=saved["step"];snapshot=saved
    old=NATIVE/"evaluations"/f"step-{step:08d}.json"
    if old.is_file() and old.with_suffix(".csv").is_file():return path,step,old
    dest=ROOT/"evaluations"/f"native-tdmpc2-{step:08d}.json"
    if not dest.exists():
        if snapshot is None:snapshot=load(path)
        if snapshot["step"]!=step:raise ValueError("Sparse baseline checkpoint changed while loading")
        cfg=cfg_to_dataclass(OmegaConf.create(dict(ENV)))
        model=BatchedTDMPC2(cfg,ENV["drive_envs"]);model.load(snapshot);model.model.eval()
        del snapshot
        # The original evaluation function consults module-level output paths.
        # Only redirect those outputs to this experiment.
        with patch.object(validation,"ROOT",ROOT),patch.object(validation,"validation_path",lambda _:dest),patch.object(validation,"ensure_curve",lambda:None):
            validation.evaluate(model,cfg,None,step)
    return path,step,dest


def main():
    initialize()
    complete=read(ROOT/"logs/complete.json")
    if complete["ego_steps"]!=STEPS:raise ValueError("Incomplete PPO run")
    reference=reference_identity(read(NATIVE/"evaluations/step-02000000.json")["scenarios"])
    if [r[0] for r in reference]!=MAPS:raise ValueError("Changed native validation set")
    curve=[]
    for s in MILESTONES:
        packet=load(ROOT/"checkpoints"/f"step-{s:08d}.pt")
        if packet["ego_steps"]!=s:raise ValueError("Wrong PPO milestone")
        metrics=measured(ROOT/"evaluations"/f"step-{s:08d}.json",reference)
        diag={k:packet["metrics"][k] for k in ("lr","approx_kl","action_std_long","action_std_steer","executed_std_long","executed_std_steer")}
        curve.append(dict(ego_steps=s,**metrics,**diag))
    atomic_csv(ROOT/"learning_curve.csv",curve)
    tmp=ROOT/"per_scene_10m.tmp"
    shutil.copyfile(ROOT/"evaluations"/f"step-{STEPS:08d}.csv",tmp)
    tmp.replace(ROOT/"per_scene_10m.csv")
    torch.backends.cudnn.benchmark=True
    sparse,actual,sparse_eval=sparse_reference()
    references=[
      ("native_multiagent_ppo","native","tanh(mean)",STEPS,ROOT/"checkpoints/final.pt",ROOT/"evaluations"/f"step-{STEPS:08d}.json"),
      ("native_multiagent_ddr_v1","DDR-v1","MPPI",STEPS,DDR/"checkpoints/10m/final.pt",DDR/"evaluations/mppi-10000000.json"),
      ("native_multiagent_ddr_v1","DDR-v1","Actor-only",STEPS,DDR/"checkpoints/10m/final.pt",DDR/"evaluations/actor-10000000.json"),
      ("native_multiagent_tdmpc2","native","MPPI",actual,sparse,sparse_eval)]
    comparison=[dict(run=name,reward=reward,policy=policy,training_ego_steps=s,checkpoint=str(ck),per_scene_csv=str(path.with_suffix(".csv")),
                     **measured(path,reference)) for name,reward,policy,s,ck,path in references]
    atomic_csv(ROOT/"comparison.csv",comparison)
    result=dict(training=complete,config=read(ROOT/"configs/resolved.json"),validation_seed=ENV["drive_eval_seed"],
                learning_curve=curve,comparison=comparison,diagnostics=dict(
                approx_kl="target-row-weighted PPO KL estimate across four epochs on the milestone rollout",
                action_std="learned pre-tanh Gaussian standard deviation at checkpoint, longitudinal then steering",
                executed_std="empirical post-tanh action standard deviation on the milestone training rollout"),
                per_scene_10m=str(ROOT/"per_scene_10m.csv"))
    atomic_json(ROOT/"summary.json",result)
    print("PPO and three native references complete",[(r["run"],r["policy"],r["training_ego_steps"],r["successes"]) for r in comparison],flush=True)

if __name__=="__main__":main()

