"""Replay-only reward-discount counterfactual on identical real first-life trajectories."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch
from diagnose_actor_inputs import ROOT, checkpoint, cpu_heads


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def classify(replay):
    cap = replay["capacity"]
    start, length = np.asarray(replay["spans"]).T
    keep = (start >= max(0, replay["total_rows"]-cap)) & (length >= 2)
    start, length = start[keep], length[keep]
    end = start+length-1
    fields = replay["fields"]
    # C bridge stores true outgoing observations before reset or respawn.
    obs = fields["obs"].numpy()
    goald = 200*np.hypot(obs[:,0],obs[:,1])
    speed = 100*np.abs(obs[:,2]).astype(np.float64)
    speed_sum = np.r_[0., np.cumsum(np.r_[speed, speed])]
    left = start % cap
    avg_speed = (speed_sum[left+length] - speed_sum[left+1]) / (length-1)
    arrived = fields["terminated"][end % cap].numpy()==1.
    timeout = (~arrived) & fields["truncated"][end % cap].numpy().astype(bool)
    if not (arrived | timeout).all():
        raise ValueError("Unterminated first life")
    dist = goald[end%cap]
    initial = fields["initial_goal_distance"][end%cap].numpy()
    err=np.abs(goald[start%cap]-initial)
    if not np.isfinite(err).all() or np.max(err)>0.05:
        raise ValueError(f"Initial distance reconstruction disagrees with native label: {np.nanmax(err)}")
    return start,end, dict(success=arrived, low_speed_timeout=timeout & (avg_speed<1),
                           near_goal_timeout=timeout & (dist<3),
                           timeout_2_to_3m=timeout & (dist>=2)&(dist<3),
                           all_timeout=timeout), dict(goal_distance_max_start_error_m=float(err.max()),
                           goal_distance_p99_start_error_m=float(np.quantile(err,.99))), avg_speed, dist


def prepare(rep, n, seed):
    src=rep["replay"]
    cap=src["capacity"]
    start,end,masks,identity,avg_speed,end_d=classify(src)
    rng=np.random.default_rng(seed)
    chosen={k:np.sort(rng.choice(np.flatnonzero(v), min(n,int(v.sum())), replace=False))
            for k,v in masks.items()}
    which=np.unique(np.concatenate(list(chosen.values())))
    fields=src["fields"]
    parts=[]
    eps=[]
    for ep in which:
        s,e=start[ep],end[ep]
        # Every query is the real pre-action observation, not the row containing its reward.
        absolute=np.arange(s,e,dtype=np.int64)
        rewards=fields["reward"][(absolute+1)%cap].numpy().astype(np.float64)
        if not np.isfinite(rewards).all():
            raise ValueError("Missing transitions")
        gr=[]
        for gamma in (0.95,0.99):
            ret=np.empty_like(rewards)
            x=0.
            for j in reversed(range(len(ret))):
                x=rewards[j]+gamma*x
                ret[j]=x
            gr.append(ret)
        parts.append((np.full(len(absolute),ep),absolute%cap,(absolute+1)%cap,e-absolute,*gr,
                      np.full(len(absolute),rewards[-1])))
        eps.append(dict(episode=int(ep), map_id=int(fields["map_id"][s%cap]), absolute_start=int(s),
                        absolute_end=int(e), T=int(e-s), arrived=bool(masks["success"][ep]),
                        groups="|".join(k for k,v in chosen.items() if np.isin(ep,v)),
                        mean_speed_mps=float(avg_speed[ep]),final_distance_m=float(end_d[ep]),
                        reward_at_last_step=float(rewards[-1]),finite_095_at_start=float(gr[0][0]),
                        finite_099_at_start=float(gr[1][0])))
    cols=[np.concatenate([part[k] for part in parts]) for k in range(7)]
    info=dict(**identity, full_episode_counts={k:int(v.sum()) for k,v in masks.items()},
              sampled_episode_counts={k:int(len(v)) for k,v in chosen.items()})
    return fields,cap,end,chosen, cols, eps, info


def obs_at(f,ix):
    return torch.cat((f["obs"][ix],f["condition"][ix]),dim=-1)


@torch.inference_mode()
def score(agent, pool, seed):
    from common import math
    f,cap,end,selected,cols,_,_=pool
    ep,ix,outgoing,remaining,g95,g99,last_reward=cols
    unique,inverse=np.unique(ep,return_inverse=True)
    model=agent.model.eval()
    # Evaluating five decoded heads on matching executed actions avoids spurious pair-sampling differences.
    vals=[]
    for start in range(0,len(ix),256):
        k=slice(start,start+256)
        z=model.encode(obs_at(f,ix[k]),None)
        q=math.two_hot_inv(model.Q(z,f["action"][outgoing[k]],None,return_type="all"),agent.cfg)
        vals.extend(q.mean(0).flatten().tolist())
    preds=np.asarray(vals)
    # Training Target: true final encoded observation, stochastic policy action, minimum
    # of two separately decoded Target Q heads. Repeat to estimate conditional expectation.
    # All model snapshots share the same RNG and state/episode ordering within a cohort.
    final=(end[unique]%cap)
    all_targets=[]
    torch.manual_seed(seed)
    for begin in range(0,len(final),256):
        zj=model.encode(obs_at(f,final[begin:begin+256]),None)
        values=[]
        for _ in range(16):
            aj,_=model.pi(zj,None)
            values.append(model.Q(zj,aj,None,return_type="min",target=True))
        all_targets.extend(torch.stack(values).mean(0).ravel().tolist())
    arrived=(f["terminated"][end[ep]%cap].numpy()==1.)
    tail=np.where(arrived,0.,np.asarray(all_targets)[inverse])
    d95,d99=.95**remaining,.99**remaining
    b95,b99=d95*tail,d99*tail
    return dict(predicted_reward_q=preds,finite_095=g95,finite_099=g99,
                finite_change_099_minus_095=g99-g95,
                last_observed_reward_change=(.99**(remaining-1)-.95**(remaining-1))*last_reward,
                earlier_observed_reward_change=(g99-g95)-(.99**(remaining-1)-.95**(remaining-1))*last_reward,
                target_q_at_timeout_end_before_discount=tail,bootstrap_095=b95,bootstrap_099=b99,
                bootstrap_change_099_minus_095=b99-b95,with_boot_095=g95+b95,with_boot_099=g99+b99)


def summarize(pool, model, gamma, predictions):
    f,cap,end,selected,cols,_,_=pool
    ep,ix,outgoing,remaining,g95,g99,last_reward=cols
    ret=[]
    native=f"{gamma:.2f}".replace(".","")
    q=predictions["predicted_reward_q"]
    fraw=predictions["finite_"+native]
    braw=predictions["with_boot_"+native]
    extra=dict(q_minus_own_gamma_finite=q-fraw, q_minus_own_gamma_with_boot=q-braw,
               mae_vs_own_gamma_finite=np.abs(q-fraw), mae_vs_own_gamma_with_boot=np.abs(q-braw))
    for group,epids in selected.items():
        mask=np.isin(ep,epids)
        for typ,rows in (("every_pre_action",mask),("episode_start", mask & np.r_[True, ep[1:]!=ep[:-1]]),
                         ("final_pre_action",mask & (remaining==1))):
            if not rows.any(): continue
            ret.append(dict(model=model, model_gamma=gamma, group=group, scope=typ,
                            n_episodes=len(epids), n_states=int(rows.sum()),
                            remaining_steps_mean=float(remaining[rows].mean()),
                            **{k:float(v[rows].mean()) for k,v in (predictions|extra).items()}))
    return ret


def summary_lines(rows):
    def get(group):
        return next(r for r in rows if r["cohort"]=="B300k" and r["model"]=="B@300K"
                    and r["scope"]=="episode_start" and r["group"]==group)
    goal,slow,near=(get(g) for g in ("success","low_speed_timeout","near_goal_timeout"))
    return ["", "## 同一批 B 300K 轨迹的结果", "",
            f"成功起点的有限回报随折扣提高增加 {goal['finite_change_099_minus_095']:.3f}；其中 {goal['last_observed_reward_change']:.3f} 来自最后一个真实奖励，更早奖励贡献 {goal['earlier_observed_reward_change']:.3f}。低速超时的平均变化为 {slow['finite_change_099_minus_095']:.3f}，近终点超时为 {near['finite_change_099_minus_095']:.3f}。三组采用同一算法逐帧重算。",
            "", f"B 300K 在成功轨迹起点的预测 Q 与自身折扣的有限回报相差 {goal['q_minus_own_gamma_finite']:.3f}。低速与近终点超时的实际末态 Target Q 自举贡献分别为 {slow['bootstrap_099']:.3f} 和 {near['bootstrap_099']:.3f}，计入后起点 Q 相对目标仍偏低 {abs(slow['q_minus_own_gamma_with_boot']):.3f} 和 {abs(near['q_minus_own_gamma_with_boot']):.3f}。这表明真实到达奖励受到更高权重时，预测仍有明显偏差。仅凭这些只读测量无法把策略表现变化单独归因于折扣或 Critic。"]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--episodes-per-group",type=int,default=128)
    p.add_argument("--threads",type=int,default=2)
    opts=p.parse_args()
    torch.set_num_threads(opts.threads)
    torch.set_num_interop_threads(1)
    gamma_models=[("C_v4@100K",ROOT.parent/"C_v4/checkpoints/step-00100000.pt"),
                  ("C_v4@200K",ROOT.parent/"C_v4/checkpoints/step-00200000.pt"),
                  ("prefix@100K",ROOT/"prefix/checkpoints/step-00100000.pt"),
                  ("B@200K",ROOT/"B/checkpoints/step-00200000.pt"),
                  ("B@300K",ROOT/"B/checkpoints/step-00300000.pt")]
    fp=ROOT/"analysis/decline"
    fp.mkdir(parents=True,exist_ok=True)
    rows=[]; episodes=[]; cohorts={}
    for label,rp in (("prefix100k",ROOT/"prefix/checkpoints/resume_100k.pt"),
                     ("B300k",ROOT/"B/checkpoints/resume.pt")):
        rep=checkpoint(rp)
        pool=prepare(rep,opts.episodes_per_group,20261212)
        _,_,_,_,_,records,info=pool
        cohorts[label]=dict(path=str(rp),steps=rep["training_world_steps"],**info)
        episodes.extend(dict(cohort=label,**x) for x in records)
        for name,path in gamma_models:
            snap=checkpoint(path)
            agent=cpu_heads(snap)
            preds=score(agent,pool,20261212)
            rows.extend(dict(cohort=label,**x) for x in summarize(pool,name,snap["spec"]["reward_discount"],preds))
            print(label,name,flush=True)
    write_csv(fp/"discount_by_group.csv",rows)
    write_csv(fp/"discount_sampled_episodes.csv",episodes)
    (fp/"discount_sources.json").write_text(json.dumps(dict(
        cohorts=cohorts, weights={n:str(p) for n,p in gamma_models}, episode_sampling_seed=20261212,
        reward="Recorded DDR-v3; actual actions and subsequent behavior are fixed by each FIFO.",
        cohorts_definition=dict(success="Native first-life terminated (including concurrent timeout)",
            low_speed_timeout="Pure timeout; mean speed magnitude across all post-action observations <1 m/s",
            near_goal_timeout="Pure timeout, actual last goal distance <3m",
            timeout_2_to_3m="Pure timeout, actual last goal distance in [2,3)m"),
        aggregation="Independently sample up to indicated complete episodes per stratum. Strata overlap. Every_pre_action weights frames equally; episode_start weights lives equally. Echoed n_episodes is the same for all scopes.",
        online="Reward Q: stochastic training heads, evaluated deterministically as mean of five separately decoded online heads on in-cache executed action.",
        bootstrap="16 repeated stochastic policy draws with min of two random target Q heads at the real pre-reset final observation. Each model and cohort reuses the same randomness. For each model hold the terminal estimate fixed between 0.95 and 0.99. This estimates expected bootstrap under the original update; the original historical draws were not saved.",
        shift="Same-state same-action diagnostics; future behavior is the observed trajectory, not necessarily the policy of each queried model."),
        ensure_ascii=False,indent=2)+"\n")
    report=["# 同轨迹折扣与 Reward Q",'',
            "使用两份完整 FIFO 的首生轨迹，按原生观测恢复速度和终点距离。每组最多抽取 "+str(opts.episodes_per_group)+" 条轨迹，各模型复用同一组真实观测和动作。低速超时指全程平均速度 <1 m/s，近终点超时指末端余距 <3 m；二者可重叠。下表每条首生轨迹等权。",'',
            "| FIFO | 模型（原 γ） | 结局 | 轨迹数 | 真实 G(.95) | 真实 G(.99) | 末步奖励引起的 Δ | 其余已观测奖励引起的 Δ | 原 γ 超时自举增量 | 预测 Q | Q − 原 γ 有限回报 | Q − 原 γ 含自举回报 |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        if r["scope"]!="episode_start" or r["group"] not in ("success","low_speed_timeout","near_goal_timeout"):continue
        kk="bootstrap_"+f'{r["model_gamma"]:.2f}'.replace(".","")
        nums=["finite_095","finite_099","last_observed_reward_change","earlier_observed_reward_change",kk,"predicted_reward_q","q_minus_own_gamma_finite","q_minus_own_gamma_with_boot"]
        report.append(f'| {r["cohort"]} | {r["model"]} ({r["model_gamma"]}) | {r["group"]} | {r["n_episodes"]} | '+
                      " | ".join(f"{r[k]:.4f}" for k in nums)+" |")
    report+=["","完整的逐帧、起点、末动作分层均值和误差见 discount_by_group.csv。discount_sampled_episodes.csv 列出每条入选首生轨迹。截断末端自举来自对应权重的 Target Reward Q 与策略动作，共重复 16 次估计训练目标的条件期望；自然到达的自举为零。超时后的实际环境奖励未被观察。不同权重在同一行为轨迹上的差异同时包含策略和价值差异。"]
    report.extend(summary_lines(rows))
    (fp/"discount.md").write_text("\n".join(report)+"\n")


if __name__=="__main__":
    main()
