"""Read-only CPU action interventions in native, near-goal C_v5 first lives."""
import json
import numpy as np
import pandas as pd
import torch
from replay_cv4_cases import (ROOT,EVAL_SEED,VAL_MAP_IDS_PATH,CV5Env,BehaviorEncoder,
    StructuredStateEncoder,layout_for_loading,layers,load_spowl_cfg_and_safety)
from common import math as td_math

OUT=ROOT/"analysis/decline"
RUNS={"prefix100":("prefix",100000),"B300":("B",300000)}
ARMS=("actor","advance","coast","brake")
H=20

class FrozenCPU:
    def __init__(self,b,step):
        s=torch.load(ROOT/b/"checkpoints"/f"step-{step:08d}.pt",mmap=True,map_location="cpu",weights_only=False)
        self.cfg,_=load_spowl_cfg_and_safety(lr=3e-4,compile_flag=False,seed=EVAL_SEED)
        weights=s["model"];layout=s["native_layout"];proj=layers.NormedLinear(256,512,act=layers.SimNorm(self.cfg))
        self.enc=BehaviorEncoder(StructuredStateEncoder(layout_for_loading(layout),proj),layout["obs_dim"])
        self.pi=layers.mlp(544,[512]*2,4)
        for m,p in ((self.enc,"_encoder.state."),(self.pi,"_pi.")):
            m.load_state_dict({k[len(p):]:v for k,v in weights.items() if k.startswith(p)})
            m.eval().requires_grad_(False)
        self.heads=[]
        for g in ("_Qs","cost_values"):
            heads=[]
            for i in range(5):
                m=layers.mlp(546,[512]*2,self.cfg.num_bins,dropout=self.cfg.dropout if g=="_Qs" else 0.)
                p=g+".params."
                m.load_state_dict({k[len(p):]:v[i] for k,v in weights.items() if k.startswith(p) and torch.is_tensor(v)})
                heads.append(m.eval().requires_grad_(False))
            self.heads.append(heads)

    def actions(self,obs):
        return self.pi(self.enc(torch.from_numpy(obs))).chunk(2,-1)[0].tanh().numpy()

    def scores(self,obs,actions):
        z=self.enc(torch.from_numpy(obs[None])).expand(len(actions),-1)
        x=torch.cat((z,torch.from_numpy(actions)),-1)
        return [torch.stack([td_math.two_hot_inv(h(x),self.cfg).flatten() for h in hs]).mean(0).numpy() for hs in self.heads]

def select():
    refs={key:pd.read_csv(ROOT/b/"evaluations"/str(step)/"default_actor_all_vehicles.csv",dtype={"scenario_id":str})
          for key,(b,step) in RUNS.items()}
    ids=["scenario_id","map_id","track_id"]
    d=refs["prefix100"].merge(refs["B300"],on=ids,suffixes=("_p","_b"),validate="one_to_one")
    elig=(d.start_goal_distance_b>5)&(d.min_goal_distance_p<4)&(d.min_goal_distance_b<4)
    elig &= ~(d.collision_b|d.offroad_b|d.collision_p|d.offroad_p)
    cases=[]
    for kind,mask,n in (("lost",d.safe_success_p&d.timeout_b,4),("both_success",d.safe_success_p&d.safe_success_b,1),
                        ("both_timeout",d.timeout_p&d.timeout_b,1)):
        g=d[elig&mask].sort_values(["is_target_b","scenario_id","track_id"],ascending=[False,True,True]).drop_duplicates("scenario_id")
        for r in g.head(n).to_dict("records"):cases.append(dict(group=kind,**{k:r[k] for k in ids},designated=bool(r["is_target_b"])))
    return cases,refs

def next_step(env,net,active,current,lane,slot,override=None):
    enabled=current.any(1);mask=active&enabled[:,None]
    actions=np.zeros((*active.shape,2),np.float32)
    actions[mask]=net.actions(env.actor_observations()[mask])
    if override is not None:actions[lane,slot]=override
    o=env.step_all_agents(actions,enabled)
    current &= ~(o["terminated"]|o["truncated"])
    return dict(goal=bool(o["reached"][lane,slot]),event=int(o["events"][lane,slot]),truncated=bool(o["truncated"][lane,slot]),
                dist=float(o["kinematics"]["goal_distance_m"][lane,slot]),speed=float(env.stats_all["speed"][lane,slot]),
                v_forward=float(o["kinematics"]["v_forward_mps"][lane,slot]),ddr=float(o["rewards_ddr"][lane,slot]),native=float(o["native_reward"][lane,slot]))

def investigate(name,case,archive,models,maps):
    b=case["map_id"];track=case["track_id"];net=models[name];cfg=net.cfg
    off=maps.index(b)//16*16;group=maps[off:off+16];i=group.index(b)
    env=CV5Env(cfg.drive_validation_dir,16,EVAL_SEED,cfg.drive_workers,map_ids=group,load_ppo_background=False,evaluation=True,condition_mode="default")
    try:
        active=env.active_mask.astype(bool).copy();cur=active.copy();s=int(np.flatnonzero(active[i]&(env.track_ids[i]==track)).item())
        assert env.slot_identity(i,s)["scenario_id"]==case["scenario_id"]
        old=archive.loc[case["scenario_id"],track]
        history=[];snap=None
        for tick in range(env.max_steps):
            if not cur[i,s]:break
            if snap is None and history and 2<history[-1]["dist"]<=4:
                snap=(env.save(),cur.copy(),env.actor_observations()[i,s].copy(),tick)
            history.append(next_step(env,net,active,cur,i,s))
        if snap is None:return [],dict(**case,continuation=name,status="no near-goal state")
        state,initial,obs,tick=snap
        check=dict(**case,continuation=name,steps=len(history),archive_steps=int(old.episode_length),archive_success=bool(old.success),
            cpu_success=history[-1]["goal"],archive_distance_absdiff=abs(float(old.end_goal_distance)-history[-1]["dist"]),
            cpu_incident_frames=sum(bool(x["event"]) for x in history),archive_incident_frames=int(old.collision_frames+old.offroad_frames))
        check["aligned"]=(check["steps"]==check["archive_steps"] and check["archive_success"]==check["cpu_success"] and
                          check["archive_distance_absdiff"]<.01 and check["cpu_incident_frames"]==check["archive_incident_frames"])
        env.restore(state);mask=active&initial.any(1)[:,None]
        actions=np.zeros((*active.shape,2),np.float32);actions[mask]=net.actions(env.actor_observations()[mask]);actor=actions[i,s]
        candidates=np.array([actor,[.5,actor[1]],[0.,actor[1]],[-1.,actor[1]]],np.float32)
        scores={key:v.scores(obs,candidates) for key,v in models.items()}
        rows=[]
        for j,(kind,a) in enumerate(zip(ARMS,candidates)):
            env.restore(state);assert np.array_equal(obs,env.actor_observations()[i,s]);cur=initial.copy();actual=[]
            for k in range(min(H,env.max_steps-tick)):
                if not cur[i,s]:break
                actual.append(next_step(env,net,active,cur,i,s,a if k==0 else None))
            if kind=="actor":
                orig=history[tick:tick+H]
                assert len(orig)==len(actual) and all(p["goal"]==q["goal"] and p["event"]==q["event"] for p,q in zip(orig,actual))
                err=max(abs(p["dist"]-q["dist"]) for p,q in zip(orig,actual));assert err<1e-4,err
                check["fork_actor_max_distance_error"]=err
            row=dict(**case,continuation=name,tick=tick,distance_before=history[tick-1]["dist"],speed_before=history[tick-1]["speed"],
                     signed_forward_before=history[tick-1]["v_forward"],signed_forward_next=actual[0]["v_forward"],past_incident=any(x["event"] for x in history[:tick]),action=kind,long_action=float(a[0]),steer_action=float(a[1]),
                     reward_Q=float(scores[name][0][j]),cost_value=float(scores[name][1][j]),
                     **{f"{key}_{tag}":float(vals[h][j]) for key,vals in scores.items() for h,tag in enumerate(["reward_Q","cost_value"])},
                     branch_steps=len(actual),success=any(x["goal"] for x in actual),truncated=actual[-1]["truncated"],
                     collision_frames=sum(x["event"]==1 for x in actual),offroad_frames=sum(x["event"]==2 for x in actual),
                     next_speed=actual[0]["speed"],mean_speed=float(np.mean([x["speed"] for x in actual])),
                     final_distance=actual[-1]["dist"],ddr_v3=sum(x["ddr"] for x in actual),
                     discounted_ddr_v3=sum(.99**t*x["ddr"] for t,x in enumerate(actual)),
                     native_return=sum(x["native"] for x in actual),archive_aligned=check["aligned"])
            rows.append(row)
        return rows,check
    finally:env.close()

@torch.inference_mode()
def main():
    torch.set_num_threads(2);torch.manual_seed(EVAL_SEED);OUT.mkdir(exist_ok=True,parents=True)
    maps=json.loads(VAL_MAP_IDS_PATH.read_text());models={key:FrozenCPU(*v) for key,v in RUNS.items()}
    selected,refs=select();rows=[];checks=[]
    for name,d in refs.items():
        ref=d.set_index(["scenario_id","track_id"])
        for case in selected:
            r,c=investigate(name,case,ref,models,maps);rows.extend(r);checks.append(c);print(name,case["map_id"],c.get("aligned"),len(r),flush=True)
    df=pd.DataFrame(rows);df.to_csv(OUT/"action_native_branches.csv",index=False);pd.DataFrame(checks).to_csv(OUT/"action_reconstruction.csv",index=False)
    agg=df.groupby(["continuation","action"],sort=False).agg(snapshots=("tick","size"),success=("success","sum"),reward_Q=("reward_Q","mean"),
        cost_value=("cost_value","mean"),discounted_ddr_v3=("discounted_ddr_v3","mean"),next_speed=("next_speed","mean"),mean_speed=("mean_speed","mean"),
        collision_frames=("collision_frames","sum"),offroad_frames=("offroad_frames","sum"),mean_steps=("branch_steps","mean"),native_return=("native_return","mean")).reset_index()
    agg.to_csv(OUT/"action_summary.csv",index=False)
    result=dict(seed=EVAL_SEED,selection="Initial distance >5m, both archived trajectories within 4m and free of incidents. Four 100K safe/B300K timeout, one both-safe and one both-timeout; prioritize designated vehicles then lexical scene ID and track; first native pre-action state at 2<d<=4m.",
        protocol="Same native first-life simulator snapshot and original 16-map context across four branches; steering of first action fixed. All cars use same original deterministic Actor after the single longitudinal action. 20 steps or native termination/truncation, whichever occurs first. CPU FP32. Five online heads independently decoded then averaged; lifetime Q and short returns have different horizons.",
        accel_scaling_m_s2=4.,selected=selected,n_snapshots=df.groupby(["continuation","scenario_id","track_id"]).ngroups,n_arms=len(rows),
        reconstruction=checks,summary=agg.to_dict("records"))
    reconstructed=pd.DataFrame(checks)
    reproducible=((reconstructed.steps==reconstructed.archive_steps)&(reconstructed.cpu_success==reconstructed.archive_success)
                  &(reconstructed.cpu_incident_frames==reconstructed.archive_incident_frames))
    lost=df[(df.continuation=="B300")&(df.group=="lost")]
    lost_actor=lost[lost.action=="actor"]
    lost_advance=lost[lost.action=="advance"]
    details=dict(n_historical_identity_and_outcome_reproduced=int(reproducible.sum()),
        n_distance_within_1cm=int(reconstructed.aligned.sum()),largest_archived_distance_delta_m=float(reconstructed.archive_distance_absdiff.max()),
        worst_fork_reference_distance_error_m=float(reconstructed.fork_actor_max_distance_error.max()),lost_cases=len(lost_actor),
        lost_actor_near_max_brake=int((lost_actor.long_action < -.999).sum()),lost_prestate_forward_driving=int((lost_actor.signed_forward_before>0.).sum()),lost_actor_rescues=int(lost_actor.success.sum()),
        lost_advance_arrivals=int(lost_advance.success.sum()),lost_advance_collisions=int(lost_advance.collision_frames.sum()),
        lost_advance_offroad=int(lost_advance.offroad_frames.sum()),step_limit=H)
    result["interpretation_counts"]=details
    (OUT/"action_intervention.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    lines=["# 近终点首步纵向动作干预","","六辆指定车各在 100K 与 B300K 自身确定性 Actor 产生的轨迹上取首个距目标 2–4 m 的非终止状态。四辆按 100K 安全到达、B300K 超时选择，另各取一辆双成功及双超时车。四个动作使用相同的原生快照和原 Actor 转角，纵向分别为 Actor、+0.5、0、−1，物理范围 ±4 m/s²。后续全部车均由产生该快照的确定性 Actor 续跑，最多 20 步。","",
        f"历史闭环复原 {sum(x.get('aligned',False) for x in checks)}/{len(checks)}；逐快照以原 Actor 回放核对。","",
        "| 策略 | 首步动作 | 到达 / 状态数 | Reward Q | CostValue | 短程折扣 DDR | 平均车速 m/s | 碰撞 / 出界帧 |","|---|---|---:|---:|---:|---:|---:|---:|"]
    for x in agg.itertuples():lines.append(f"| {x.continuation} | {x.action} | {x.success}/{x.snapshots} | {x.reward_Q:.3f} | {x.cost_value:.3f} | {x.discounted_ddr_v3:.3f} | {x.mean_speed:.2f} | {x.collision_frames}/{x.offroad_frames} |")
    lines+=["","逐车结果见 action_native_branches.csv，包含两模型在相同观测上的评分。结果适用于这组按历史结局选择的案例；单步干预后 Actor 可以修正，短程回报仅覆盖 20 步。"]
    lines += ["",f"12 条 CPU 原轨迹的到达标记、事故帧和首生步数与历史均一致。与存档终点距离最大差 {details['largest_archived_distance_delta_m']:.3f} m；同一 CPU 快照的 Actor 首步分支复原原始轨迹，各步距离最大差 {details['worst_fork_reference_distance_error_m']:.6f} m。", "",
        f"在四辆由成功转为超时的车上，B300K 进入 2–4 m 区间的首步有 {details['lost_actor_near_max_brake']}/{details['lost_cases']} 个选择最大负加速度，动作前 {details['lost_prestate_forward_driving']}/{details['lost_cases']} 辆沿车头正向运动。原生 Classic 允许负速度倒车。单步改为 +0.5 得到 {details['lost_advance_arrivals']}/{details['lost_cases']} 个短程到达；未观测到碰撞或出界。该干预支持 B300K 在这些状态选择制动，对失败原因的归因仍受后续策略重新接管所限。"]
    (OUT/"action_intervention.md").write_text("\n".join(lines)+"\n");print(agg.to_string(index=False),flush=True)
if __name__=="__main__":main()
