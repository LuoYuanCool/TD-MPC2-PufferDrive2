"""C_v3-B figures from immutable checkpoint evaluations and sampled training telemetry."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
A = ROOT.parent / "C_v3_a_first_life"
ARMS = {"B1":"B1_event_pid", "B2":"B2_event_no_actor_cost"}
COLORS = {"C_v3-A":"#555d79","B1":"#147b75","B2":"#c35332"}
STEPS = (4,10,20,50,100,150,200)
MODES = {"Actor":"homo_actor","Reward MPPI":"target_reward_mppi_bg_same_actor","Safe MPPI":"target_spowl_bg_same_actor"}


def read(path):
    return json.loads(path.read_text())


def metric_series(ax, dataset, key, percentage=False):
    for arm, rows in dataset.items():
        xy = [(x, r[key]) for x,r in rows if r.get(key) is not None]
        if xy:
            x, y = zip(*xy)
            ax.plot(x,np.asarray(y)*(100 if percentage else 1), color=COLORS[arm], label=arm,
                    marker="o" if len(x)<15 else None, markersize=3.7, linewidth=1.25)


def panels(dataset, specs, title, save_path, *, xlabel, columns=3):
    fig, axs = plt.subplots((len(specs)+columns-1)//columns,columns,
                            figsize=(3.7*columns,3.1*((len(specs)+columns-1)//columns)),squeeze=False)
    fig.suptitle(title,fontsize=13)
    for ax,(label,key,percentage) in zip(axs.flat,specs):
        metric_series(ax,dataset,key,percentage)
        ax.set_title(label,fontsize=10)
        ax.set_xlabel(xlabel)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(frameon=False,fontsize=8)
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=0.20)
    for ax in axs.flat[len(specs):]:
        ax.set_visible(False)
    fig.tight_layout(pad=1.4)
    fig.savefig(save_path,bbox_inches="tight",dpi=180)
    plt.close(fig)


def plot():
    figures=ROOT/"figures"
    figures.mkdir(exist_ok=True)
    a10=read(ROOT/"reference_evaluations/A10M/homo_actor.json")
    historical=read(ROOT/"checks/event_reward.json")["first_life_historical"]
    hist={r["step"]//1000:r for r in historical}
    driving = {"C_v3-A":[(0,a10["all_agents"])]}
    near = {"C_v3-A":[(0,a10["first_life_behavior"]["outside"])]}
    for k in (50,100,150,200):
        r=read(A/f"evaluations/C_v3_{1000*k}/homo_actor.json")
        a=r["all_agents"].copy()
        h=hist[k]
        a.update(ddr_v1_return=h["ddr_v1"],ddr_v2_return=h["ddr_v2"],
                 frames_per_collision=h["collision_steps"]/h["collision_events"] if h["collision_events"] else None,
                 frames_per_offroad=h["offroad_steps"]/h["offroad_events"] if h["offroad_events"] else None)
        driving["C_v3-A"].append((k,a))
        near["C_v3-A"].append((k,r["first_life_behavior"]["outside"]))
    drift={}
    ref=read(ROOT/"checks/actor_drift_A10M.json")
    for arm, path in ARMS.items():
        driving[arm]=[(0,a10["all_agents"])]
        near[arm]=[(0,a10["first_life_behavior"]["outside"])]
        drift[arm]=[(0,ref)]
        for k in STEPS:
            folder=ROOT/path/"evaluations"/str(k*1000)
            r=read(folder/"homo_actor.json")
            driving[arm].append((k,r["all_agents"]))
            near[arm].append((k,r["first_life_behavior"]["outside"]))
            drift[arm].append((k,read(folder/"actor_drift.json")))
    x="Training world steps (thousands)"
    panels(driving,[
        ("Safe arrivals (%)","safe_success_rate",True),("Arrivals (%)","reached_rate",True),
        ("DNF (%)","dnf_rate",True),("Average speed (m/s)","average_speed",False),
        ("Route completion (%)","route_completion",True),("Distance (km)","distance_km",False)],
        "Shared Actor driving on 1,802 first-life vehicles", figures/"driving.png",xlabel=x)
    panels(driving,[
        ("Collision events/km","collisions_per_km",False),("Off-road events/km","offroads_per_km",False),
        ("Frames per collision event","frames_per_collision",False),("Frames per off-road event","frames_per_offroad",False),
        ("Average episode Cost (frames)","episode_cost",False),("DDR-v1 episode return","ddr_v1_return",False),
        ("Event-DDR episode return","ddr_v2_return",False),("Collision vehicles (%)","collision_rate",True),
        ("Off-road vehicles (%)","offroad_rate",True)],
        "Accident frequency, duration and reward per vehicle",figures/"accidents_and_rewards.png",xlabel=x)
    panels(near,[
        ("Completion after entering 3 m (%)","near_goal_completion_rate",True),
        ("Timeouts ending at 2–3 m","n_timeout_2_3m",False),("Mean speed within 2–3 m (m/s)","mean_speed_2_3m",False)],
        "Near-goal driving in outside-start vehicles",figures/"near_goal.png",xlabel=x)
    train={}
    for arm,path in {"C_v3-A":A,**{g:ROOT/p for g,p in ARMS.items()}}.items():
        with (path/"logs/training.jsonl").open() as stream:
            train[arm]=[(r["gradient_updates"]/1000,{**r,**(r.get("grad_diag") or {})})
                        for line in stream if (r:=json.loads(line)).get("phase")=="train"]
    panels(train,[
        ("Batch Reward Q mean","reward_q_mean",False),("Q width (P95−P05)","reward_q_p95_minus_p05",False),
        ("RunningScale","pi_scale",False),("Effective PID multiplier","lam_k",False),
        ("Weighted Cost / Reward gradient","grad_ratio_rho_g",False),("Gradient cosine","cos_gR_gC",False)],
        "Actor updates on first-life Replay", figures/"q_pid_gradients.png",xlabel="Gradient updates (thousands)")
    early={arm:[(k,r) for k,r in rows if k<=50] for arm,rows in train.items()}
    panels(early,[("Reward loss","reward_loss",False),("Reward Q loss","value_loss",False),
                  ("Distinct training maps, including warmup","unique_maps_seen",False)],
           "Early updates and map exposure",figures/"early_losses_and_maps.png",xlabel="Gradient updates (thousands)")
    panels(drift,[("Mean deterministic action L2 vs A10M","action_l2_vs_A10M",False),
                  ("KL(current || A10M)","policy_kl_vs_A10M",False),("Mean pre-tanh std","actor_std_mean",False)],
           "Policy drift on identical validation reset observations",figures/"fixed_actor_probe.png",xlabel=x)
    fig, axs=plt.subplots(2,3,figsize=(11,6.5))
    fig.suptitle("200K target control on 224 outside-start scenes with shared deterministic Actor traffic")
    keys=[("Safe arrivals (%)","safe_success",100),("Arrivals (%)","success",100),
          ("Collisions (%)","collision_rate",100),("Off-road (%)","offroad_rate",100),
          ("Route completion (%)","route_completion",100),("Average speed (m/s)","average_speed",1)]
    for ax,(label,key,factor) in zip(axs.flat,keys):
        for j,(arm,path) in enumerate(ARMS.items()):
            values = [read(ROOT/path/"evaluations/200000"/f"{track}.json")["target_outside"][key]*factor
                      for track in MODES.values()]
            ax.bar(np.arange(3)+(j-.5)*.34,values,width=.34,label=arm,color=COLORS[arm])
        ax.set_title(label,fontsize=10)
        ax.set_xticks(range(3),list(MODES),fontsize=9)
        ax.spines[["top","right"]].set_visible(False)
        ax.legend(frameon=False,fontsize=8)
    fig.tight_layout(pad=1.4)
    fig.savefig(figures/"target224_planning.png",bbox_inches="tight",dpi=180)
    plt.close(fig)
    return sorted(str(f.relative_to(ROOT)) for f in figures.glob("*.png"))


if __name__ == "__main__":
    plot()
