"""Assemble the final comparison from the three measured target-trip datasets."""
import json
from statistics import fmean
from paths import ROOT, HISTORY, STAGES
from validation import atomic_csv, atomic_json, summarize, validation_path, KEYS

NATIVE = HISTORY/"evaluations/tdmpc2-seed-1.json"
DDR = ROOT.parent/"ddr_v1/evaluations/step-10000000.json"
LABELS = ("SDC-only 原生奖励","SDC-only DDR-v1","原生多智能体＋冻结 PPO")
DISPLAYS = ("到达率","碰撞率","出界率","超时率","原生平均累计回报","路线完成度","平均车速")
LAST = STAGES[-1]

def read(path):
    return json.loads(path.read_text())

def figures(rows):
    m=summarize(rows)
    outside=[r for r in rows if r["start_goal_distance"]>=2.]
    m["outside_clean_successes"]=sum(bool(r["success"]) and not (r["collision_rate"] or r["offroad_rate"]) for r in outside)
    return m

def fmt(key,val):
    if key in ("episode_reward","average_speed"):
        return f"{val:.3f}"
    return f"{val:.2%}"

def report():
    complete=read(ROOT/"logs/complete.json")
    scores=[read(validation_path(s)) for s in STAGES]
    ids=read(ROOT/"configs/validation-map-ids.json")
    by_model=[]
    for path in (NATIVE,DDR,validation_path(LAST)):
        rows=read(path)["scenarios"]
        by_map={r["map_id"]:r for r in rows}
        if len(rows)!=256 or set(by_map)!=set(ids):
            raise ValueError(f"Validation map set differs in {path}")
        rows=[by_map[m] for m in ids]
        for r in rows:
            if "timeout_rate" not in r:
                # The previous SDC adapter recorded a truncation only for a time limit without success.
                r["timeout_rate"]=bool(r["truncated"])
        by_model.append(rows)
    native,ddr,mixed=by_model
    for i in range(len(ids)):
        if len({group[i]["scenario_id"] for group in by_model})!=1:
            raise ValueError(f"WOMD scenario mismatch for map {ids[i]}")
    totals=[figures(g) for g in by_model]
    pairs=[]
    for i,m in enumerate(ids):
        ref=native[i]
        comp=mixed[i]
        pair=dict(map_id=m,scenario_id=ref["scenario_id"],target_track_id=comp["target_track_id"],
                  target_is_sdc=comp["target_is_sdc"],ppo_agents=comp["ppo_agents"],
                  start_distance_difference_m=comp["start_goal_distance"]-ref["start_goal_distance"])
        for tag,g in zip(("sdc_native","sdc_ddr","mixed"),by_model):
            pair.update({f"{tag}_{k}":g[i][k] for k in KEYS})
        pairs.append(pair)
    atomic_csv(ROOT/"evaluations/paired-10m.csv",pairs)
    bg_rows=[r for r in mixed if r["ppo_agents"]>0]
    solo_rows=[r for r in mixed if r["ppo_agents"]==0]
    sub={k:figures(rows) if rows else None for k,rows in
         (("with_ppo_background",bg_rows),("no_other_controlled_agents",solo_rows))}
    comparable=sum(r["target_is_sdc"] and abs(r["start_distance_difference_m"])<0.01 for r in pairs)
    discordant={}
    for label,g in zip(LABELS[:2],by_model[:2]):
        discordant[label]={"gained":sum(not a["success"] and bool(b["success"]) for a,b in zip(g,mixed)),
                           "lost":sum(bool(a["success"]) and not b["success"] for a,b in zip(g,mixed))}
    config=read(ROOT/"configs/resolved.json")
    aggregate=dict(training=complete,settings=config,metrics=dict(zip(LABELS,totals)),
                   milestones=[dict(ego_steps=s["ego_steps"],**s["metrics"]) for s in scores],
                   matched_womd_ids=len(ids),matched_sdc_start_within_1cm=comparable,
                   sdc_targets=sum(bool(r["target_is_sdc"]) for r in mixed),traffic_subsets=sub,
                   paired_changes_in_success=discordant,source_evaluations=[str(x) for x in (NATIVE,DDR,validation_path(LAST))])
    atomic_json(ROOT/"summary.json",aggregate)
    prev,shaped,new=totals
    delta=(new["success"]-prev["success"])*100
    shifted=(new["outside_success_rate"]-prev["outside_success_rate"])*100
    ppo_average=fmean(r["ppo_agents"] for r in mixed)
    cfg=config["tdmpc2"]
    text=["# PufferDrive 2.0 原生多智能体 TD-MPC2，Seed 1",
          "",f"10,000,000 个目标车环境步和 {complete['updates']:,} 次 TD-MPC2 更新已完成。"
          f"冻结 PPO 执行了 {complete['background_actions']:,} 次背景动作。训练、保存与验证共用 {complete['elapsed_seconds']/3600:.2f} 小时，"
          f"全程吞吐 {LAST/complete['elapsed_seconds']:.1f} 目标车步/秒。","",
          f"最终模型在固定 256 个场景中到达 {new['successes']} 次（{new['success']:.2%}）。与原生奖励 SDC-only 相比，总到达率变化 {delta:+.2f} 个百分点。"
          f"起点在 2 m 目标半径外的 {new['outside_scenarios']} 个场景中，到达 {new['outside_successes']} 次（{new['outside_success_rate']:.2%}），"
          f"其中全程无碰撞且无出界 {new['outside_clean_successes']} 次。目标外到达率较原生奖励 SDC-only 变化 {shifted:+.2f} 个百分点。","",
          "## 相同目标车指标下的 10M 对照","",
          "| 指标 | "+" | ".join(LABELS)+" |","| --- | ---: | ---: | ---: |"]
    for k,label in zip(KEYS,DISPLAYS):
        if k=="average_speed":
            label+="（m/s）"
        text.append("| "+label+" | "+" | ".join(fmt(k,t[k]) for t in totals)+" |")
    text.extend(["| 目标外起点到达 | "+" | ".join(f"{t['outside_successes']}/{t['outside_scenarios']}" for t in totals)+" |",
                 "| 目标外起点无事故到达 | "+" | ".join(f"{t['outside_clean_successes']}/{t['outside_scenarios']}" for t in totals)+" |",
                 "",f"三个模型的 WOMD 场景 ID 逐一相同。本轮 {aggregate['sdc_targets']}/256 选中官方 SDC，"
                 f"{comparable}/256 同时满足 SDC 一致和初始目标距离差低于 1 cm。逐场景与原生奖励 SDC-only 配对，"
                 f"有 {discordant[LABELS[0]]['gained']} 个场景从未到达变为到达，{discordant[LABELS[0]]['lost']} 个从到达变为未到达。","",
                 "## 固定场景学习曲线","",
                 "| 目标车步数 | 到达率 | 目标外到达 | 碰撞率 | 出界率 | 超时率 | 原生回报 | 路线完成度 | 平均车速（m/s） |",
                 "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for s in scores:
        t=s["metrics"]
        text.append(f"| {s['ego_steps']:,} | {t['success']:.2%} | {t['outside_successes']}/{t['outside_scenarios']} | "
                    f"{t['collision_rate']:.2%} | {t['offroad_rate']:.2%} | {t['timeout_rate']:.2%} | {t['episode_reward']:.3f} | "
                    f"{t['route_completion']:.2%} | {t['average_speed']:.3f} |")
    if bg_rows:
        b=sub["with_ppo_background"]
        text.extend(["",f"{len(bg_rows)} 个验证场景有其他官方受控智能体，目标车在其中到达 {b['successes']} 次，碰撞率 {b['collision_rate']:.2%}、出界率 {b['offroad_rate']:.2%}。"
                     f"{len(solo_rows)} 个场景只有目标车受控。全体场景平均有 {ppo_average:.2f} 个 PPO 背景智能体。"])
    if new["outside_successes"] == 0:
        driving = "本轮没有观察到从目标半径外起步并抵达的行程。"
    elif new["outside_successes"] * 2 < new["outside_scenarios"]:
        driving = "模型已经能在部分需要实际行驶的场景抵达目标，但在多数目标外起步场景中仍无法完成行程。"
    elif new["outside_clean_successes"] * 2 < new["outside_scenarios"]:
        driving = "模型已在至少半数目标外起步场景中抵达，但全程无碰撞且无出界的到达仍只占少数。"
    else:
        driving = "模型能在至少半数目标外起步场景中全程无碰撞、无出界地抵达。"
    first=scores[0]["metrics"]
    text.extend(["","## 驾驶表现与统计口径","",driving,"",
                 f"从 500k 到 10M，目标外到达由 {first['outside_successes']}/{first['outside_scenarios']} 变为 "
                 f"{new['outside_successes']}/{new['outside_scenarios']}。最终仍有 {new['outside_scenarios']-new['outside_successes']} 个目标外场景未到达，"
                 f"全体场景碰撞率为 {new['collision_rate']:.2%}、出界率为 {new['offroad_rate']:.2%}。"
                 f"本轮为单个训练种子；背景行为、官方原生观测与到达后的重生规则均随环境协议一起变化，无法由该对照单独确定其中一项的因果效应。","",
                 "- 每个验证场景从原始 WOMD 初始状态启动，统计目标车第一次到达或时间上限为止的行程。到达、碰撞和出界取自原生仿真，碰撞、出界按本段行程是否发生计数，可与到达或超时同时发生。",
                 "- 超时指目标车到时间上限仍未到达。累计回报逐步加总目标车原生奖励。路线完成度使用历史定义，到达记 1，否则取 1 减剩余目标距离与初始目标距离之比并限制到 [0,1]。车速先按各行程的仿真步取均值，再对场景等权平均。",
                 "- 两个 SDC-only 模型的可动背景按 WOMD 回放。本轮用原生多智能体控制列表，除目标车外逐个运行冻结的 Seed 42 连续 PPO。各车独立维护 LSTM，按原生生命周期清零。历史模型使用到达停车，本轮训练保留到达重生。每段行程结束前的真实观测写入 Replay，重生后的观测开始下一段。",
                 f"- 训练场景池 10,000 张地图，{cfg['drive_envs']} 个并行场景。直接使用原生 {cfg['obs_shape']['state'][0]} 维观测和二维连续 Classic 控制，加速度范围 ±4 m/s²、转向角范围 ±1 rad。"
                 "TD-MPC2 从零训练，γ=0.95、H=3、每次规划 512 个候选、6 轮、64 个精英、24 条策略先验轨迹，批量 256，Replay 容量 1,000,000。",
                 "- 验证种子 20261119。TD-MPC2 使用原有 MPPI 评估模式，固定内部搜索随机数并关闭执行动作上的探索噪声。背景车执行 tanh(mean)。此前 PPO 自博弈复评使用采样动作，两项评估的统计对象与分母不同。",
                 "", "## 文件","",
                 "- 最终目标车权重：[checkpoints/step-10000000.pt](checkpoints/step-10000000.pt)。所有里程碑完整续训状态位于 [checkpoints/resume/](checkpoints/resume/)。",
                 "- [逐场景结果](evaluations/step-10000000.csv)、[三组配对数据](evaluations/paired-10m.csv)、[学习曲线](learning_curve.csv)、[结果汇总](summary.json) 和 [训练日志](logs/training.jsonl)。",
                 f"- 冻结背景 PPO 来自 `{config['ppo_checkpoint']}`。运行 `./run.sh` 可从本实验最新完整状态恢复。",""])
    tmp=ROOT/"REPORT.md.tmp"
    tmp.write_text("\n".join(text))
    tmp.replace(ROOT/"REPORT.md")
    print(f"Completed report and three-way 256-scenario comparison: {ROOT/'REPORT.md'}",flush=True)

if __name__=="__main__":
    report()
