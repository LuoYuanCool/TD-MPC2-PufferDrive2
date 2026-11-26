import shutil
from offline_common import *

def main():
    finish=read(A/"logs/complete.json")
    stages=finish["offline_milestones"]
    curve=[]
    def entry(folder,file,group,mode,steps,updates,added):
        data=read(folder/"evaluations"/(file+".json"))
        if [r["map_id"] for r in data["scenarios"]]!=IDS:raise ValueError("Scene order differs")
        rows=data["scenarios"]
        fixed=[(r["scenario_id"],r["target_track_id"],r["start_goal_distance"]) for r in rows]
        if group=="ppr_v1" and not curve:entry.initial=fixed
        if entry.initial!=fixed:raise ValueError("Targets differ")
        curve.append(dict(group=group,policy=mode,online_training_steps=steps,offline_updates=added,
                          cumulative_updates=updates,**data["metrics"]))
    for n in (100000,250000,500000):
        entry(PPR,f"step-{n:08d}","ppr_v1","MPPI",n,n,0)
    start=finish["start_updates"]
    for n in stages:entry(A,f"mppi-{n:06d}","offline_a","MPPI",finish["start_ego_steps"],start+n,n)
    entry(A,"actor-final","offline_a","Actor-only",finish["start_ego_steps"],start+stages[-1],stages[-1])
    atomic_csv(A/"learning_curve.csv",curve)
    for label,filename in ((f"mppi-{stages[-1]:06d}","per_scene_final_mppi.csv"),("actor-final","per_scene_final_actor.csv")):
        shutil.copyfile(A/"evaluations"/(label+".csv"),A/filename)
    summary=dict(ppr_pause=read(A/"logs/ppr-pause.json"),training=finish,batch=read(A/"probes/batch.json"),
                 probe_population=read(A/"probes/population.json"),probes={k:read(A/"probes"/(k+".json")) for k in ("ppr-100k","ppr-500k","a-final")},
                 learning_curve=curve,weights=str(A/"checkpoints/final.pt"))
    atomic_json(A/"summary.json",summary)
if __name__=="__main__": main()

