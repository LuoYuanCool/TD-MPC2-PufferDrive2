"""Create a compact measured comparison, including the archived same-budget control."""
import json,os,shutil
from settings import *

def read(p): return json.loads(p.read_text())
def measured(path):
    v=read(path)
    if v["evaluation_seed"]!=BASE["drive_eval_seed"] or [r["map_id"] for r in v["scenarios"]]!=IDS:
        raise ValueError("Native and PPR fixed validation protocols differ")
    metrics=v["metrics"]
    if metrics["scenarios"]!=256 or metrics["outside_scenarios"]!=224:raise ValueError("Unexpected validation denominators")
    return dict(ego_steps=v["ego_steps"],**metrics)

def main():
    completed=read(ROOT/"logs/complete-2000000.json")
    if completed["ego_steps"]!=2_000_000 or completed["updates"]!=2_000_000:raise ValueError("Incomplete 2M")
    offline=read(OFFLINE/"manifest.json")
    sources=[]
    scenario_ids=set()
    for mode in offline["modes"]:
        with (OFFLINE/mode["mode"]/"episodes.jsonl").open() as log:
            scenario_ids.update(json.loads(line)["scenario_id"] for line in log)
        sources.append({k:v for k,v in mode.items() if k!="shards"})
    if scenario_ids.intersection(offline["validation_womd_ids"]):raise ValueError("Validation scene in PPO storage")
    primary=[measured(ROOT/f"evaluations/step-{s:08d}.json") for s in STAGES]
    baselines={str(s):measured(NATIVE/f"evaluations/step-{s:08d}.json") for s in (1_000_000,2_000_000,5_000_000)}
    peer=read(NATIVE/"evaluations/step-02000000.json")["scenarios"]
    current=read(ROOT/"evaluations/step-02000000.json")["scenarios"]
    if any((a["scenario_id"],a["target_track_id"],a["start_goal_distance"])!=(b["scenario_id"],b["target_track_id"],b["start_goal_distance"])
           for a,b in zip(current,peer)):raise ValueError("Target identities or starting conditions differ")
    prefix=[json.loads(l) for l in (ROOT/"logs/first-100.jsonl").read_text().splitlines()]
    if [r["update"] for r in prefix]!=list(range(1,101)) or any(r["ego_steps"]!=1000 or r["ppo_windows"]!=128 or r["online_windows"]!=128 for r in prefix):
        raise ValueError("Cold start or measured half-batches differ")
    keys=list(completed["window_means"])
    first={k:sum(r[k] for r in prefix)/len(prefix) for k in keys}
    logged=[json.loads(l) for l in (ROOT/"logs/training.jsonl").read_text().splitlines()]
    counted=sum(row["measured_updates"] for row in logged)
    if counted!=completed["updates"]:raise ValueError("Missing measured update intervals")
    output=ROOT/"per_scene_2m.csv";tmp=output.with_suffix(".tmp")
    shutil.copyfile(ROOT/"evaluations/step-02000000.csv",tmp);tmp.replace(output)
    comp={k:primary[-1][k]-baselines["2000000"][k] for k in
          ("success","outside_success_rate","collision_rate","offroad_rate","episode_reward","timeout_rate","route_completion","average_speed")}
    comp.update(new_success=sum(bool(a["success"]) and not b["success"] for a,b in zip(current,peer)),
                lost_success=sum(bool(b["success"]) and not a["success"] for a,b in zip(current,peer)))
    pre=read(ROOT/"logs/precheck.json")
    result=dict(native_pause=read(ROOT/"logs/native-pause.json"),
                offline=dict(teacher_weights=str(PPO_CHECKPOINT),teacher_agent_steps=offline["teacher_agent_steps"],
                    precheck={k:v for k,v in pre.items() if k!="train_maps"},mode_summaries=sources,
                    transitions=offline["transitions"],complete_episodes=offline["complete_episodes"],plus_one=offline["native_plus_one"],
                    collision_episode_rate=offline["collision_episode_rate"],offroad_episode_rate=offline["offroad_episode_rate"],
                    unique_training_scenarios=len(scenario_ids),shared_womd_validation_scenarios=0),
                training=dict(ego_steps=completed["ego_steps"],updates=counted,online_warmup=1000,pretraining_updates=0,
                    elapsed_seconds=completed["elapsed_seconds"],replay_capacity=1_000_000,ppo_windows=128,online_windows=128,
                    batch_size=256,seed=1),
                measured_window_counts=dict(first_100=first,all_updates=completed["window_means"],totals=completed["window_totals"],
                   convention="actual H=3 rewards/terminations only; goal = native target terminal; far clean = initial distance >=15m and no collision or offroad in entire target life"),
                validation_seed=BASE["drive_eval_seed"],learning_curve=primary,native_references=baselines,
                ppr_minus_native_2m=comp,probes=read(ROOT/"probes/summary.json"),
                files=dict(final=str(ROOT/"checkpoints/final.pt"),resume=str(ROOT/"checkpoints/resume.pt"),
                     offline_manifest=str(OFFLINE/"manifest.json"),per_scene_2m=str(output),
                     learning_curve=str(ROOT/"learning_curve.csv"),first_100=str(ROOT/"logs/first-100.jsonl"),
                     intervals=str(ROOT/"logs/training.jsonl")))
    atomic_json(ROOT/"summary.json",result)
    print("PPR-v1 2M complete",primary[-1],"native 2M",baselines["2000000"],flush=True)

if __name__=="__main__":main()
