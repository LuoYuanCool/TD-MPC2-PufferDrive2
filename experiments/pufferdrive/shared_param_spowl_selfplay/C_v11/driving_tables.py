"""Read only the finished C_v11 driving tables. No model or simulator dependencies."""
import csv
from pathlib import Path

OUT = Path(__file__).resolve().parent / "analysis"
GROUPS = ("R", "A", "B", "C", "D")
MODELS = GROUPS + ("V10-I", "V8-A")
COHORTS = {"fixed": "固定集", "independent": "复评一", "fresh": "复评二"}
EFFECTS = {"reward_main": "收益主效应", "safety_main": "风险主效应", "D-B-C+A": "交互"}
TESTS = ("D-A", "D-R", "D-B", "D-C", "B-A", "C-A", "A-R", *EFFECTS)
HISTORY = ("R-V10-I", "D-V10-I", "D-V8-A", "R-V8-A")


def index(name, *keys):
    with (OUT / (name+".csv")).open(encoding="utf8", newline="") as file:
        d = {}
        for row in csv.DictReader(file):
            key = tuple(row[k] for k in keys)
            if key in d:
                raise ValueError(f"Non-unique row in {name}: {key}")
            d[key] = row
        return d


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|---|" + "---:|" * (len(header)-1)]
    for row in rows:
        assert len(header) == len(row)
        lines.append("| " + " | ".join(map(str, row)) + " |")
    return "\n".join(lines)


def pct(r, k="safe_success_rate"):
    return f"{float(r[k]):.2%}"


def safe(r):
    return f"{r['n_safe_success']}/{r['n']} ({pct(r)})"


def ci(r, k="safe_success", precision=2):
    return " ".join((f"{float(r[k+'_delta']):+.{precision}f}",
                     f"[{float(r[k+'_low']):+.{precision}f}, {float(r[k+'_high']):+.{precision}f}]"))


def label(k):
    return EFFECTS.get(k, k.replace("-", " − ", 1))


def net(r):
    return (f"{r['safe_success_rescue']} / {r['safe_success_lost']} / "
            f"{int(r['safe_success_net']):+d}")


def render():
    raw = index("distance_strata", "cohort", "scope", "band", "step", "model")
    pairs = index("paired_comparisons", "cohort", "scope", "band", "kind", "comparison")
    late = index("driving_stability", "band", "scope", "model")
    delta = index("temporal_comparisons", "band", "scope", "model", "kind")
    auc = index("area", "band", "axis", "model")
    auc_diff = index("area_comparisons", "band", "axis", "comparison")

    def car(g, band="all", cohort="fixed", scope="all_agents", t=300000):
        return raw[cohort, scope, band, str(t), g]

    def diff(k, band="all", cohort="fixed", kind="endpoint", scope="all_agents"):
        return pairs[cohort, scope, band, kind, k]

    sections = [
        "## 真实闭环驾驶",
        "固定集以 300K 全车无事故到达率为主要终点，主要比较 D − A。公共 250K 只评一次。"
        "每组从 255K 到 300K 每 5K 评一次，300K 另评两套历史复评集，合计 61 次全车评估。"
        "三套各有 256 个场景，复评一和复评二分别沿用 C_v5 和 C_v7 的名单，均有历史使用记录。"
        "各车按默认驾驶偏好执行同一确定性 Actor。V10-I 和 V8-A 取自已归档的评估。",
        "### 固定集 300K",
        "每辆车只统计首次生命周期。无事故到达、发生事故、无事故超时三项互斥，合计 1,802 辆。"
        "事故包括碰撞或出界，事故后到达仍归事故。总到达与总超时另行统计。长途指初始距离至少 100 米。"
    ]
    rows, motion = [], []
    for g in MODELS:
        r = car(g)
        rows.append((g, safe(r), f"{r['n_incident']} ({pct(r,'incident_rate')})",
                     f"{r['n_dnf']} ({pct(r,'dnf_rate')})", safe(car(g, "≥100")),
                     safe(car(g, scope="target_all")), safe(car(g, scope="target_outside"))))
        motion.append((g, *(pct(r, k+"_rate") for k in ("success", "collision", "offroad", "timeout", "long_stationary")),
                       f"{float(r['average_speed']):.2f}", pct(r, "route_completion"),
                       f"{float(r['collision_per_km']):.2f} / {float(r['offroad_per_km']):.2f}"))
    sections += [
        table(["组", "全车安全到达", "事故", "无事故超时", "长途安全到达", "指定车安全到达", "圈外指定车安全到达"], rows),
        table(["组", "总到达", "碰撞", "出界", "总超时", "持续停车", "均速 m/s", "路线完成", "碰撞 / 出界事件每 km"], motion),
        "持续停车指车速低于 0.5 m/s 至少连续 3 秒，分母为全部首生车。每公里事件数以总事件数除以总里程。"
        "两类事故可发生在同一车上。速度与路线完成度按车辆等权平均。",
        "### 里程分层",
        table(["首生距离 m", "辆数", *MODELS], (
            (band, car("R", band)["n"], *(pct(car(g, band)) for g in MODELS))
            for band in ("<25", "25–50", "50–100", "100–150", "150–200", "≥200"))),
        "各格为固定集无事故到达率。区间含下界、以右端为开区间。",
        "### 逐车配对与跨步反传效应",
        "每套场景内按 scenario_id 和 track_id 配对。每次有放回抽取 256 个场景，同一抽样保留该场景中所有车辆、策略与时点，"
        "按重采样后的车数重算各项比例。方括号为 20,000 次配对重采样的 95% 百分位区间，比例差用百分点表示。"
        "区间仅反映 Seed 1 下的场景不确定性。救回指右侧模型未安全到达而左侧模型安全到达，转失相反。",
        "收益主效应为 [(B−A)+(D−C)]/2，风险主效应为 [(C−A)+(D−B)]/2，交互为 D−B−C+A。"
        "每次抽样直接计算四组联合效应。交互衡量独立训练后的闭环结果，固定参数的梯度可加性另由短测验证。"
        "D−R 包含整个想象目标及跨步路径的变化。"
    ]
    rows = []
    for k in TESTS + HISTORY:
        r = diff(k)
        rows.append((label(k), net(r) if k not in EFFECTS else "—", ci(r), ci(r, "incident"),
                     ci(r, "dnf"), ci(r, "average_speed")))
    sections.append(table(["300K 对照", "救回 / 转失 / 净增", "全车安全到达差", "事故率差", "无事故超时差", "均速差 m/s"], rows))
    rows = []
    for k in ("D-A", "D-R", "D-B", "D-C", *EFFECTS):
        rows.append((label(k), ci(diff(k, "<100")), ci(diff(k, "≥100")),
                     ci(diff(k, scope="target_all")), ci(diff(k, scope="target_outside"))))
    sections += [
        table(["300K 安全到达差", "中短途", "长途", "指定车", "圈外指定车"], rows),
        "### 两套历史场景复评"
    ]
    rows = []
    for cohort in ("independent", "fresh"):
        for g in MODELS:
            r = car(g, cohort=cohort)
            rows.append((COHORTS[cohort], g, safe(r), pct(r, "incident_rate"), pct(r, "dnf_rate"),
                         safe(car(g, "≥100", cohort)), f"{float(r['average_speed']):.2f}",
                         pct(r, "route_completion")))
    sections.append(table(["场景集", "组", "全车安全到达", "事故", "无事故超时", "长途安全到达", "均速 m/s", "路线完成"], rows))
    sections.append(table(["安全到达差", "复评一全车", "复评二全车", "复评一长途", "复评二长途"], (
        (label(k), *(ci(diff(k, band, cohort)) for band in ("all", "≥100") for cohort in ("independent", "fresh")))
        for k in TESTS+HISTORY)))

    sections += [
        "### 250K 至 300K 后期稳定性",
        "下表为固定集无事故到达车辆数，每格依次列全车和长途。",
        table(["更新 K", *GROUPS, "V10-I"], (
            (t//1000, *(f"{car(g,t=t)['n_safe_success']} / {car(g,'≥100',t=t)['n_safe_success']}"
                        for g in GROUPS+("V10-I",))) for t in range(250000,300001,5000))),
        "![五组固定集闭环曲线](figures/driving.png)"
    ]
    rows = []
    for g in GROUPS+("V10-I",):
        r = late["all", "all_agents", g]
        d = delta["all", "all_agents", g, "300K-250K"]
        peaks = "、".join(str(int(float(s))//1000) for s in r["safe_success_peak_steps"].split(","))
        rows.append((g, f"{float(r['safe_success_initial']):.2f}%", f"{float(r['safe_success_final']):.2f}%",
                     ci(d), f"{float(r['safe_success_mean5']):.2f} ± {float(r['safe_success_sd5']):.2f}",
                     f"{float(r['safe_success_peak']):.2f}% @ {peaks}", ci(delta["≥100", "all_agents", g, "300K-250K"])))
    sections += [
        table(["组", "起点", "终点", "安全到达差", "末五点均值 ± 标准差 %", "峰值 @ K", "长途安全到达差"], rows),
        "末五点为 280K、285K、290K、295K、300K，标准差按这五点的总体标准差计算。"
        "峰值只描述途中波动。末五点差值区间使用相同重采样保留时点相关性。",
        table(["末五点对照", "全车安全到达差", "长途安全到达差", "事故率差", "无事故超时差"], (
            (label(k), ci(diff(k, kind="mean5")), ci(diff(k, "≥100", kind="mean5")),
             ci(diff(k, kind="mean5"), "incident"), ci(diff(k,kind="mean5"), "dnf"))
            for k in TESTS+("R-V10-I",))),
        "### 相同新增交互量与相同耗时"
    ]
    axes = ("first_life_transitions", "train_seconds", "wall_seconds")
    ends = [float(auc["all", axis, "R"]["common_endpoint"]) for axis in axes]
    sections += [
        f"五组分别从共同起点积分至 {ends[0]:,.0f} 条新增首生转移、{ends[1]:,.1f} 秒训练时间和 {ends[2]:,.1f} 秒墙钟时间。"
        "首生转移按已完整提交的轨迹计，可能跨相邻记录边界。墙钟按权重可用时刻计入此前各次评估，"
        "不计公共预拟合、排队和停机时间。各横轴均取五组共同覆盖区间，在实测点间线性插值，用梯形面积除以区间长度。"
        "归一化面积表示区间平均无事故到达率，仅用于比较 250K 之后的续训效率。",
        table(["组", "同首生转移量", "同训练时间", "同墙钟", "长途同首生转移量", "长途同墙钟"], (
            (g, *(f"{float(auc[band,axis,g]['safe_success_normalized']):.2f}%" for band, axis in
                   [("all", a) for a in axes]+[("≥100", axes[0]), ("≥100", axes[2])])) for g in GROUPS)),
        table(["归一化面积差", "同首生转移量", "同训练时间", "同墙钟"], (
            (label(k), *(ci(auc_diff["all",axis,k]) for axis in axes)) for k in TESTS)),
        "[首生转移曲线](figures/first_life.png) · [墙钟曲线](figures/wall_time.png) · "
        "[逐节点结果](learning_curve.csv) · [分层表](analysis/distance_strata.csv) · "
        "[结局转移](analysis/transition_matrices.csv) · [配对与交互](analysis/paired_comparisons.csv) · "
        "[时间差](analysis/temporal_comparisons.csv) · [曲线面积](analysis/area.csv) · "
        "[面积差](analysis/area_comparisons.csv)"
    ]
    return "\n\n".join(sections)


def render_readout():
    obs = index("readout", "cohort", "model")
    rows = []
    for cohort in ("independent", "fresh"):
        for g in "ABCD":
            r = obs[cohort, g]
            rows.append((COHORTS[cohort], g, f"{int(r['frames']):,}", f"{float(r['drive_mae']):.5f}",
                         f"{float(r['drive_pred']):.5f} / {float(r['drive_true']):.5f}",
                         f"{pct(r,'incident_pred')} / {pct(r,'incident_true')}", f"{float(r['incident_brier']):.5f}",
                         f"{pct(r,'safe_goal_pred')} / {pct(r,'safe_goal_true')}", f"{float(r['safe_goal_brier']):.5f}"))
    return "\n\n".join((
        "### 300K 复评轨迹的单步读出",
        "所有首生决策帧等权，包含事故后仍可行动的帧。每格预测均值在前，实际均值在后。"
        "过程奖励为 DDR-v4 扣除终点项。当步事故包括事故与到达同帧，当步无事故到达仅指该帧到达且无事故。"
        "此处为单步概率校准，整段安全到达另按首生历史统计。R 只用局部 Critic，无这两个读出。",
        table(["场景集", "组", "帧数", "过程 MAE", "过程均值", "当步事故", "事故 Brier", "当步无事故到达", "到达 Brier"], rows),
        "各组读出使用各自策略访问的复评轨迹，[单步统计](analysis/readout.csv) 同时受访问分布和模型变化影响。"
    ))
