import shutil
from native_reward_env import B
from offline_common import *
def main():
    finish=read(B/"logs/complete-2000000.json")
    if (finish["step"],finish["updates"],finish["measured_steps"])!=(2000000,2000000,2000000):raise ValueError("Incomplete experiment B")
    ref=read(NATIVE/"evaluations/step-02000000.json")["scenarios"]
    freqs=(100000,250000,500000,1000000,2000000)
    comparisons=[]
    def entry(path,group,policy,n):
        record=read(path);rows=record["scenarios"]
        fields=("map_id","scenario_id","target_track_id","start_goal_distance")
        if (record["evaluation_seed"]!=BASE["drive_eval_seed"] or len(rows)!=256 or record["metrics"]["outside_scenarios"]!=224 or
            any(any(a[k]!=b[k] for k in fields) for a,b in zip(rows,ref))):raise ValueError("Different fixed validation targets")
        comparisons.append(dict(group=group,policy=policy,online_training_steps=n,**record["metrics"]))
    for n in freqs:entry(B/f"evaluations/mppi-{n:08d}.json","native_ddr_v1","MPPI",n)
    entry(B/"evaluations/actor-02000000.json","native_ddr_v1","Actor-only",2000000)
    for n in (1000000,2000000,5000000):entry(NATIVE/f"evaluations/step-{n:08d}.json","native_sparse","MPPI",n)
    atomic_csv(B/"learning_curve.csv",comparisons)
    for label in ("mppi","actor"):
        shutil.copyfile(B/"evaluations"/(label+"-02000000.csv"),B/("per_scene_2m_"+label+".csv"))
    atomic_json(B/"summary.json",dict(training=finish,smoke=read(B/"logs/smoke.json"),validation_seed=BASE["drive_eval_seed"],
                learning_curve=comparisons,parameters=read(B/"configs/resolved.json")["original_ddr_parameters"]))
if __name__=="__main__":main()

