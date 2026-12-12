"""Read native reset flags and join completed first-life evaluations; never advance a scene."""
import ctypes as ct
from functools import lru_cache
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent
EXPERIMENTS = ROOT.parents[1]
OUT = ROOT / "analysis/lifecycle"
HIST = ROOT.parent / "C_v4"
sys.path.insert(0, str(ROOT.parent))
from common_sp import EVAL_SEED, VAL_MAP_IDS_PATH
from cv5_env import CV5Env

KEY = ["map_id", "scenario_id", "track_id"]
SCOPES = ("all_agents", "target_all", "target_outside")
LIMITS = json.loads((EXPERIMENTS / "native_multiagent_tdmpc2/configs/resolved.json").read_text())["tdmpc2"]


def read_json(path):
    return json.loads(path.read_text())


def initial_states(maps, tag):
    """Take row 0 (ego) of an existing read-only native observer, cross-check public obs[5]."""
    cache = OUT / f"reset_{tag}.csv"
    if cache.exists():
        saved = pd.read_csv(cache, dtype={"scenario_id": str})
        if list(saved.map_id.drop_duplicates()) != maps or saved.duplicated(KEY).any():
            raise ValueError(f"Reset cache map mismatch {tag}")
        return saved
    observer = ct.CDLL(str(EXPERIMENTS / "native_multiagent_phys_bptt_spowl/stage0_audit/build/observer.so"))
    observe = observer.audit_frame
    observe.argtypes = [ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_void_p]
    observe.restype = None
    batch = int(LIMITS["drive_envs"])
    frame = np.zeros((32, 21), dtype=np.float64)
    partners = np.empty(31, dtype=np.int32)
    rows = []
    for offset in range(0, len(maps), batch):
        group = maps[offset:offset + batch]
        env = CV5Env(LIMITS["drive_validation_dir"], len(group), EVAL_SEED, 1, map_ids=group,
                     evaluation=True, condition_mode="default")
        try:
            for scene, slot in zip(*np.nonzero(env.active_mask)):
                ident = env.slot_identity(scene, slot)
                observe(env.ptrs[scene], slot, frame.ctypes.data, partners.ctypes.data)
                ego = frame[0]
                event = int(ego[8])
                if (int(ego[0]) != ident["track_id"] or int(ego[18]) != ident["entity_index"]
                        or int(ego[7]) != -1 or event not in (0, 1, 2)
                        or env.obs_all[scene, slot, 5] != int(event != 0)):
                    raise ValueError(f"Native/public reset mismatch on {ident}")
                rows.append(dict(**ident, reset_event=event, reset_vx_mps=ego[12], reset_vy_mps=ego[13]))
        finally:
            env.close()
    saved = pd.DataFrame(rows)
    if saved.duplicated(KEY).any() or saved.scenario_id.nunique() != len(maps):
        raise ValueError("Reset contains missing or duplicate scene/track identities")
    saved.to_csv(cache, index=False)
    return saved


@lru_cache(maxsize=None)
def checkpoint_progress(filename):
    ck = torch.load(filename, weights_only=False, mmap=True, map_location="cpu")
    if not ck.get("model"):
        raise ValueError(f"No saved model in {filename}")
    if "gradient_updates" in ck:
        return str(ck["experiment"]), int(ck["gradient_updates"])
    return "official_ppo", int(ck["agent_steps"])


def summarize(csv, reset, tag, series):
    mode = csv.name.removesuffix("_all_vehicles.csv")
    meta = read_json(csv.with_name(mode + ".json"))
    step = int(meta["step"])
    experiment, ck_step = checkpoint_progress(meta["checkpoint"])
    if ck_step != step or meta["evaluation_seed"] != EVAL_SEED:
        raise ValueError(f"Evaluation checkpoint or seed mismatch at {csv}")
    ppo = meta.get("ppo_checkpoint")
    if ppo and checkpoint_progress(ppo) != ("official_ppo", meta["ppo_agent_steps"]):
        raise ValueError(f"Wrong background or target PPO in {csv}")
    d = pd.read_csv(csv, dtype={"scenario_id": str})
    d = d.merge(reset[KEY+["reset_event", "start_goal_distance", "is_target"]], how="outer",
                on=KEY, validate="one_to_one", suffixes=("", "_reset"), indicator=True)
    if (not d._merge.eq("both").all() or not d.is_target.eq(d.is_target_reset).all()
            or not np.allclose(d.start_goal_distance, d.start_goal_distance_reset, rtol=0, atol=1.e-5)):
        raise ValueError(f"Initial scene, vehicle or distance mismatch {csv}")
    safe = d.success & d.collision_frames.eq(0) & d.offroad_frames.eq(0)
    if not d.safe_success.eq(safe).all():
        raise ValueError(f"Unexpected saved success definition {csv}")
    d["reset_only_then_safe_goal"] = d.reset_event.ne(0) & safe
    d["source"] = series
    d["step"] = step
    d["mode"] = mode
    d["scene_set"] = tag
    rows = []
    for scope in SCOPES:
        g = d if scope == "all_agents" else d[d.is_target]
        if scope == "target_outside":
            g = g[~g.starts_inside_goal_radius]
        initial = g.reset_event.ne(0)
        keep = g.reset_only_then_safe_goal
        rows.append(dict(scene_set=tag, source=series, step=step, mode=mode, scope=scope, n=len(g),
                         init_collision=int(g.reset_event.eq(1).sum()), init_offroad=int(g.reset_event.eq(2).sum()),
                         safe_goal_existing=int(g.safe_success.sum()), init_incident_then_safe_goal=int(keep.sum()),
                         of_those_init_collision=int((keep & g.reset_event.eq(1)).sum()),
                         of_those_init_offroad=int((keep & g.reset_event.eq(2)).sum()),
                         safe_goal_including_reset=int((~initial & g.safe_success).sum()),
                         init_incident_then_safe_goal_start_outside=int((keep & ~g.starts_inside_goal_radius).sum()),
                         of_those_eligible_goal_bonus=int((keep & g.start_goal_distance.gt(2)).sum()),
                         checkpoint=meta["checkpoint"], checkpoint_experiment=experiment, ppo_checkpoint=ppo))
    cases = d[d.reset_event.ne(0)][["source","step","mode","scene_set",*KEY,"is_target","start_goal_distance",
                   "reset_event","episode_length","success","collision_frames","offroad_frames","component_goal","reset_only_then_safe_goal"]]
    return rows, cases


def completed():
    for name, parent in [("C_v4", HIST), *[(k, ROOT/k) for k in ("baseline","prefix","A","B","C","best")]]:
        for path in sorted((parent/"evaluations").glob("*/*_all_vehicles.csv")):
            if path.with_name(path.name.replace("_all_vehicles.csv", ".json")).exists():
                yield "fixed", name, path
    for name in ("best", "C_v4"):
        for path in sorted((ROOT/"independent"/name).glob("*/*_all_vehicles.csv")):
            if path.with_name(path.name.replace("_all_vehicles.csv", ".json")).exists():
                yield "independent", name, path


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    maps = {"fixed": read_json(VAL_MAP_IDS_PATH)}
    manifest = read_json(ROOT/"configs/independent_validation.json")
    if manifest.get("available"):
        maps["independent"] = manifest["map_ids"]
    inputs = list(completed())
    resets = {tag: initial_states(maps[tag], tag) for tag in sorted({r[0] for r in inputs})}
    rows, cases = [], []
    for tag, series, path in inputs:
        records, group = summarize(path, resets[tag], tag, series)
        rows.extend(records)
        cases.append(group)
    all_rows = pd.DataFrame(rows).sort_values(["scene_set", "source", "step", "mode", "scope"])
    all_rows.to_csv(OUT/"initial_incident_outcomes.csv", index=False)
    all_initial = pd.concat(cases, ignore_index=True)
    all_initial.to_csv(OUT/"initial_incident_vehicles_by_evaluation.csv", index=False)
    hits = all_initial[all_initial.reset_only_then_safe_goal]
    hits.to_csv(OUT/"initial_incident_then_safe_goal_vehicles.csv", index=False)
    for row in all_rows.itertuples(index=False):
        if row.safe_goal_existing != row.safe_goal_including_reset + row.init_incident_then_safe_goal:
            raise ValueError("Initial-event outcome accounting failed")
    from_report(all_rows, resets, all_initial)
    print(f"Read {len(inputs)} completed evaluations and {len(resets)} reset manifests; simulated steps=0.")


def from_report(data, resets, all_initial):
    lines = ["# 原生逐车奖励与首生起点事故", "",
        "当前训练与正式评估均调用 C_v5 本地桥接产物。桥接从 PufferDrive 的 drive.h 生成 drive_observed_all.h，逐车加入 DDR 观测钩子。", "",
        "## 同一步内的速度读取", "",
        "1. c_step 先推进回放车，然后完成所有受控车的 Classic 动作，把当步位移与世界坐标系速度 vx、vy 写入车辆。再按原生槽位顺序循环计算各车的事件、奖励和到达。",
        "2. 对每辆车，先调用 measure_ddr_all，再处理该车到达。首生到达分支立即将该车 vx、vy 清零。此时车辆仍在原位置，respawn_timestep 仍为 −1。record_all_agents 在整轮奖励结束后采集原生速度，之后才对到达者执行 respawn_agent。",
        "3. DDR 对自身到达步用 (post_xy – pre_xy)/dt 求速度，对其他有效车辆直接用 other->vx / vy 计算 TTC、投影前车速度。故后序槽位若把先到达者纳入交通计算，就读到零；先序槽位仍可读到后到达者的当步速度。相邻车是否纳入 TTC 或前车规则取决于车型、几何和其余有效性过滤。该顺序语义已确认。现有逐车 CSV 无同帧邻车身份与清零前速度，无法据此量化受影响车数、风险分偏差或对训练成绩的净影响。",
        "4. set_start_position 将未受控车 vx、vy 置零；move_expert 随轨迹更新位置和航向，未同步更新 vx、vy。该语义与受控车首生到达当帧的清零是两种不同来源。", "",
        "代码位置使用本次桥接真实编译输入。"
        "[原生循环](../build/native/build/drive_observed_all.h#L2087) · "
        "[本车 DDR 与清零顺序](../build/native/build/drive_observed_all.h#L2156) · "
        "[邻车原生速度读取](../build/native/pufferdrive_ddr_v1.h#L165) · "
        "[DDR 车辆列表](../build/native/ddr_hook_all.h#L26)。", "",
        "## 初始化事故与已保存首生轨迹", "",
        "本次查询只初始化正式评估使用的原生地图，保持分组、相同初始化 seed、目标车选择和原生观测，仿真步数为 0。原生重置时先 compute_agent_metrics，再 compute_observations。"
        "读首动作前的 collision_state（1 为碰撞，2 为出界），与同车原生 obs[5] 的事故位核对。按地图、原始场景 ID 和 track ID 一对一匹配已完成评估 CSV，并核对起点到目标的距离与目标车标记。", "",
        "事故后干净到达 = 首动作前已有事故 且 首生到达 且 第 1 个实际动作至到达步的碰撞帧和出界帧均为 0。"
        "历史 safe_success 从第 1 个动作后计数；DDR 则会把 reset 时的事故写入 history.unsafe，使该首生到达的安全终点奖励不发放。初始距离≤2 m 的车辆即使没有事故，其奖励距离门也为零。"
        "逐车 CSV 保存各类事故帧总数，未保存首个动作步事故标签，无法从它单列第 1 步事故的总次数；下面的命中车辆均可确认该步零事故。", ""]
    for tag, table in resets.items():
        counts = table.reset_event.value_counts()
        lines.append(f"- {tag} 的 {table.scenario_id.nunique()} 张地图共 {len(table)} 辆首生车。reset 时碰撞 {counts.get(1,0)} 辆，出界 {counts.get(2,0)} 辆。")
    for ref, group in all_initial[(all_initial.source == "baseline") & all_initial["mode"].isin(["default_actor","all_ppo"])].groupby("mode"):
        first_action_proven = group.episode_length.eq(1) & group.success & group.offroad_frames.eq(1) & group.collision_frames.eq(0)
        if first_action_proven.any():
            ids = "、".join(f"地图 {r.map_id} 轨迹 {r.track_id}" for r in group[first_action_proven].itertuples(index=False))
            lines.append(f"- C_v4@200K 基准的 {ref} 中，{ids} 的首生均只有一个动作步；这一步到达且出界，因而能从已存帧数精确区分首动作后事件与 reset 事件。")
    lines.extend(["", "| 场景 | 模型 / 模式 | 更新步数 | 起点事故后干净到达（/全车数） | 其中起点碰撞 / 出界 | 已存无事故到达数 | 若计入起点事故的无事故到达数 |",
        "|---|---|---:|---:|---:|---:|---:|"])
    select = data[data.scope.eq("all_agents")]
    # The CSV covers every deployment; show the historical references and the full branch curves.
    select = select[(select["mode"]=="default_actor") | (select["mode"]=="all_ppo")]
    for r in select.itertuples(index=False):
        lines.append(f"| {r.scene_set} | {r.source} / {r.mode} | {r.step:,} | {r.init_incident_then_safe_goal}/{r.n} | "
                     f"{r.of_those_init_collision} / {r.of_those_init_offroad} | {r.safe_goal_existing} | {r.safe_goal_including_reset} |")
    lines.extend(["", "prefix 是 A/B 共用的 50K、100K 结果。输出只纳入已经完成的评估。全量统计含每种策略的全部车辆、全部目标车、圈外目标车三个口径，保留模型和冻结 PPO 权重路径。", "",
        "[所有评估节点与统计分母](../analysis/lifecycle/initial_incident_outcomes.csv) · "
        "[逐车命中列表](../analysis/lifecycle/initial_incident_then_safe_goal_vehicles.csv) · [全部初始事故车的首生结果](../analysis/lifecycle/initial_incident_vehicles_by_evaluation.csv) · "
        "[固定集原生初始状态](../analysis/lifecycle/reset_fixed.csv)。", ""])
    (ROOT/"reports/NATIVE_LIFECYCLE.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
