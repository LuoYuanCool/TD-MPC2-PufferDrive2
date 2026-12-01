"""Summarize the three unchanged inference paths, pairing the same ego and scenario."""
import numpy as np

from experiment_io import OUT, SPOWL, dump, read
from gate_report import NBOOT, ci


RUNS=("TD_MPC2_10M","SPOWL_10M","B0_spowl_cont","B1_phys_bptt")
MODES=("actor_only","reward_mppi","full_spowl")
FIELDS=("success","safe_success","collision_rate","offroad_rate","timeout_rate","episode_reward",
        "ddr_episode_return","route_completion","average_speed","episode_cost")
WALL=("spowl_pi_grad_norm","bptt_pi_grad_norm","grad_cosine_spowl_bptt","combined_pi_grad_norm","frac_psi_active")


def record(run,mode):
    step=10200000 if run.startswith(("B0","B1")) else 10000000
    path=OUT/run/"evaluations"/mode/f"step-{step:08d}"
    x=read(path.with_suffix(".json"))
    assert x["evaluation_seed"]==20261119 and x["step"]==step and x["metrics"]["scenarios"]==256
    assert x["outside"]["scenarios"]==224
    target=OUT/"evaluations"/run/mode
    target.mkdir(parents=True,exist_ok=True)
    for suffix in (".csv",".json"):
        link=target/(path.name+suffix)
        if not link.exists():
            link.symlink_to(path.with_suffix(suffix))
    return x


def key(r):
    return r["scenario_id"],r["target_track_id"]


def contrast(left,right):
    a,b=({key(r):r for r in x["scenarios"]} for x in (left,right))
    assert a.keys()==b.keys() and len(a)==256
    for k,z in a.items():
        x=b[k]
        assert (x["start_goal_distance"],x["map_id"],x["target_entity_index"])==(
            z["start_goal_distance"],z["map_id"],z["target_entity_index"])
    rng=np.random.default_rng(20261202)
    output={}
    for s,keys in ((256,list(a)),(224,[k for k in a if a[k]["start_goal_distance"]>=2.])):
        assert len(keys)==s
        draw=rng.integers(0,s,size=(NBOOT,s))
        differences={}
        for f in FIELDS:
            scale=100. if f in ("success","safe_success","collision_rate","offroad_rate","timeout_rate","route_completion") else 1.
            arr=np.asarray([float(a[k][f])-float(b[k][f]) for k in keys])*scale
            differences[f]=[float(arr.mean()),*[float(x) for x in np.quantile(arr[draw].mean(1),[.025,.975])]]
        output[s]=differences
    return output


def grad_summary(run):
    import json
    with (OUT/run/"logs/training.jsonl").open() as source:
        rows=[json.loads(line) for line in source]
    steps=np.diff([10_000_000,*[r["updates"] for r in rows]])
    assert sum(steps)==200_000 and (steps>0).all()
    return {key:float(np.average([r["update_means"][key] for r in rows],weights=steps)) for key in WALL}


def main():
    if not read(OUT/"results/gate1_summary.json")["passed"]:
        raise SystemExit("Gate 1 has not authorized continuation reports")
    metrics={run:{mode:record(run,mode) for mode in (("baseline",) if run=="TD_MPC2_10M" else MODES)} for run in RUNS}
    archived={}
    for mode in MODES:
        published=read(SPOWL/"evaluations"/mode/"step-10000000.json")
        refreshed=metrics["SPOWL_10M"][mode]
        a={key(r):r for r in published["scenarios"]}
        b={key(r):r for r in refreshed["scenarios"]}
        assert a.keys()==b.keys()
        archived[mode]=dict(count_changed=sum(a[k]!=b[k] for k in a),
            old_safe_outside=published["outside"]["safe_success"],
            refreshed_safe_outside=refreshed["outside"]["safe_success"])
    differences={}
    for mode in MODES:
        a,b,s=(metrics[r][mode] for r in RUNS[1:][::-1])
        differences[mode]=dict(B1_minus_B0=contrast(a,b),B1_minus_SPOWL_10M=contrast(a,s),
                               B0_minus_SPOWL_10M=contrast(b,s))
    actor=differences["actor_only"]["B1_minus_B0"][224]["safe_success"]
    full=differences["full_spowl"]["B1_minus_B0"][224]["safe_success"]
    worse_safety=any(differences["actor_only"]["B1_minus_B0"][256][k][1]>0. for k in ("collision_rate","offroad_rate"))
    benefit=actor[1]>0. and not worse_safety
    older_actor=differences["actor_only"]["B1_minus_SPOWL_10M"][224]["safe_success"]
    older_full=differences["full_spowl"]["B1_minus_SPOWL_10M"][224]["safe_success"]
    phrase=("B1 的 Actor-only 配对改善支持优先做一组同预算 Phys-Detached 消融。"
            if benefit else "B1 的 Actor-only 结果尚未达到目标外无事故到达和安全性收益判定。")
    longer=("两种模式的目标外无事故到达均低于 10M 起点，本轮尚不足以支持直接扩展至多 Seed 10M。"
            if older_actor[2]<0. and older_full[2]<0. else "是否扩展至多 Seed 10M 取决于续训效应能否复现。")
    conclusion=(f"B1 − B0 目标外无事故到达（百分点）为 Actor-only {ci(actor)}，Full SPOWL {ci(full)}。"
                f"B1 − 10M 起点在两种模式中的差值分别为 {ci(older_actor)}、{ci(older_full)}。"
                f"{phrase}{longer}置信区间来自固定场景的配对重采样，训练只使用 Seed 1。")
    cols=["模型","模式","场景","到达 %","无事故到达 %","碰撞 %","出界 %","超时 %","原生回报","DDR-v1 回报",
          "路线完成度 %","速度","单回合 Cost","折扣 Cost-to-go","Cost Limit 违规 %"]
    table_rows=[]
    flat={}
    for run,modes in metrics.items():
        flat[run]={}
        for mode,r in modes.items():
            flat[run][mode]={k:v for k,v in r.items() if k!="scenarios"}
            for n,scope,cost in ((256,"metrics","discounted_cost"),(224,"outside","outside_discounted_cost")):
                s=r[scope]
                table_rows.append([run,mode,n,*[f"{100*s[k]:.2f}" for k in FIELDS[:5]],
                    f'{s["episode_reward"]:.4f}',f'{s["ddr_episode_return"]:.4f}',f'{100*s["route_completion"]:.2f}',
                    f'{s["average_speed"]:.3f}',f'{s["episode_cost"]:.3f}',f'{r[cost]["mean"]:.3f}',
                    f'{100*r[cost]["violation_rate"]:.2f}'])
    gradients={run:grad_summary(run) for run in RUNS[-2:]}
    dump(OUT/"results/paired_200k_summary.json",dict(executed=True,training_seed=1,replicates=NBOOT,
         table_columns=cols,table_rows=table_rows,conclusion=conclusion,comparisons=differences,metrics=flat,
         gradients=gradients,reevaluation_vs_archive=archived,
         training={r:read(OUT/r/"logs/complete.json") for r in RUNS[-2:]}))
    print(conclusion,flush=True)


if __name__=="__main__":
    main()
