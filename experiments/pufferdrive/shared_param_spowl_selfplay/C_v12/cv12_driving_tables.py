"""C_v12 aggregate driving tables and figures. Does not import a simulator or touch weights."""
from pathlib import Path
import numpy as np
import pandas as pd
from C_v11.driving_tables import table

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"analysis"
SETS={"fixed":"固定集","independent":"复评一","fresh":"复评二"}
GROUPS=("R1","B1","D1","A1","R2","B2","D2","R3","B3","D3")
METHODS=("R","B","D","A")
PAIRS=("D-R","B-R","D-B")
MECH=("B-A","D-A")
AXES={"agent_transitions":"全车转移","first_life_transitions":"首生提交","step":"正式更新",
      "train_seconds":"训练秒","wall_seconds":"墙钟秒"}
TARGETS=(("all_agents","all","全车"),("all_agents","≥100","长途"),
         ("target_all","all","指定"),("target_outside","all","指定圈外"))
CATEGORIES=("safe","incident","clean_timeout")


def read(name):
    return pd.read_csv(OUT/f"{name}.csv")


def index(name,*args):
    return read(name).set_index(list(args),verify_integrity=True)


def f(x,precision=2):
    return "—" if pd.isna(x) else f"{x:.{precision}f}"


def ci(row,key="safe_success"):
    k=key+"_delta" if key+"_delta" in row else key+"_mean"
    return f'{row[k]:+.2f} [{row[key+"_low"]:+.2f}, {row[key+"_high"]:+.2f}]'


def safe(row):
    return f"{int(row.n_safe_success)}/{int(row.n)} ({row.safe_success_rate:.2%})"


def mean_detail(x,key="safe_success"):
    return ("/".join(f"{x[key+'_s'+str(i)]:+.2f}" for i in range(1,4)),ci(x,key),
            f(x[key+"_sd"]),f"{int(x[key+'_positive'])}/{int(x[key+'_negative'])}")


def pictures(data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    font=Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    if font.exists():
        plt.rcParams.update({"font.family":FontProperties(fname=str(font)).get_name(),"axes.unicode_minus":False})
    out=ROOT/"figures"
    out.mkdir(exist_ok=True)
    colors=dict(R="#545c66",B="#007b60",D="#244fb3",A="#b95612")
    d=data[(data.cohort=="fixed") & (data.scope=="all_agents")]
    def curves(ax,axis,field,title,band="all",legend=True):
        k={"step":1000.,"wall_seconds":60.,"agent_transitions":1.e6}[axis]
        early=[]
        for method in METHODS:
            series=[]
            for g in GROUPS:
                if method!=g[0]:
                    continue
                sub=d[(d.band==band)&(d.model==g)].sort_values("step")
                x=sub[axis].to_numpy(float)/k
                y=sub[field].to_numpy(float)*100.
                early.append(x[sub.step.to_numpy()==100000].item())
                series.append((x,y))
                if method!="A":
                    ax.plot(x,y,color=colors[method],lw=.85,alpha=.27)
            lo=max(x[0] for x,y in series)
            hi=min(x[-1] for x,y in series)
            ticks=np.unique(np.concatenate([x for x,y in series]))
            ticks=ticks[(ticks>=lo)&(ticks<=hi)]
            values=np.mean([np.interp(ticks,x,y) for x,y in series],axis=0)
            ax.plot(ticks,values,label=method if method!="A" else "A1",color=colors[method],
                    ls="--" if method=="A" else "-",lw=1.5 if method=="A" else 2.0)
        if min(early)==max(early):
            ax.axvline(early[0],color=".35",ls=":",lw=1.1,zorder=0)
        else:
            ax.axvspan(min(early),max(early),alpha=.09,color="black",lw=0,zorder=0)
        ax.text(np.mean(early),1.01,"100K",transform=ax.get_xaxis_transform(),ha="center",va="bottom",
                fontsize=8,color=".35")
        ax.spines[["right","top"]].set_visible(False)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y",lw=.6,color=".9")
        if legend:
            ax.legend(fontsize=9,ncol=4,frameon=False,loc="best")
        ax.set_xlabel(dict(step="正式更新（千次）",wall_seconds="墙钟时间（分钟）",
                           agent_transitions="全部车辆环境转移（百万条）")[axis])
        ax.set_ylabel(title+"（%）")
    for axis,stem in (("step","driving"),("wall_seconds","wall_time"),("agent_transitions","vehicle_transitions")):
        fig,ax=plt.subplots(figsize=(8,4.2),constrained_layout=True)
        curves(ax,axis,"safe_success_rate","全车无事故到达率")
        fig.savefig(out/f"{stem}.png",dpi=160)
        plt.close(fig)
    fig,axes=plt.subplots(3,1,figsize=(8,9.6),constrained_layout=True)
    curves(axes[0],"step","incident_rate","发生事故")
    curves(axes[1],"step","dnf_rate","无事故超时",legend=False)
    curves(axes[2],"step","safe_success_rate","长途无事故到达率",band="≥100",legend=False)
    fig.savefig(out/"driving_safety.png",dpi=160)
    plt.close(fig)


def write():
    raw=read("distance_strata")
    pictures(raw)
    metrics=raw.set_index(["cohort","scope","band","model","step"],verify_integrity=True)
    pairs=index("paired_comparisons","cohort","scope","band","kind","comparison","seed")
    summary=index("paired_summary","cohort","scope","band","kind","comparison")
    area=index("area","scope","band","panel","axis","segment","model")
    delta=index("area_comparisons","scope","band","panel","axis","segment","comparison","seed")
    means=index("area_summary","scope","band","panel","axis","segment","comparison")
    threshold=index("thresholds","model","kind","threshold")
    reached=index("threshold_summary","method","kind","threshold")
    late=index("driving_stability","scope","band","model")
    deadlines=index("long_deadline","cohort","model","band","step","seconds_left")
    matrix=read("transition_matrices")
    matrix=matrix[(matrix.cohort=="fixed") & (matrix.scope=="all_agents") & (matrix.band=="all") &
                  (matrix.kind=="endpoint")].set_index(["comparison","seed","initial","final"],verify_integrity=True)
    def x(g,band="all",scope="all_agents",t=300000,c="fixed"):
        return metrics.loc[c,scope,band,g,t]
    def a(k,axis="agent_transitions",segment="full"):
        return means.loc["all_agents","all","primary",axis,segment,k]
    def s(k,c="fixed",kind="endpoint",scope="all_agents",band="all"):
        return summary.loc[c,scope,band,kind,k]
    def q(k,seed,c="fixed",kind="endpoint",scope="all_agents",band="all"):
        return pairs.loc[c,scope,band,kind,k,seed]
    def axis_info(key):
        v=area.loc["all_agents","all","primary",key,"full","R1"]
        return f"{AXES[key]} {v.start:,.1f}–{v.end:,.1f}"
    out=[
        "## 从零学习的交互与时间效率",
        "固定集每次在 256 个场景按默认偏好用本组确定性 Actor 驾驶全部车辆。每次 10K 随机热身后评估初始策略，再评估 5K、10K 以及其后每 10K 至 300K。"
        "每条曲线均有 32 个实测点，10 次独立运行共 320 次固定集闭环，0K 逐组执行。另有 20 次 300K 复评，两份名单均为沿用的历史评估场景。",
        "横轴从热身完成后的首个可评估节点开始。全车转移包含热身、正式期和重生，不含重复采样和想象。首生转移按已完整提交的轨迹累计。"
        "5K 权重精确对应更新号，已经采集的整批 16 个世界步计入交互量。墙钟计至对应权重可用时刻，含启动、热身、读出拟合、保存和此前评估。"
        "训练秒按正式训练计时器单列。R/B/D 九条曲线各横轴均取起点最大值至终点最小值，线性插值后梯形积分除以区间长度。"
        "A1 与 B1、D1 的机制比较另取三条曲线交集，不缩短九条曲线的主比较。所有积分均不外推。",
        "共同覆盖范围为"+"，".join(axis_info(k) for k in AXES)+"。",
        "同一场景内保留全部首生车，按 scenario_id 和 track_id 配对。每个场景集有放回抽取 256 个场景 20,000 次，"
        "各方法、时点和种子共享相同场景抽样，每次按重采样车辆数计算比例，每公里指标以相应总里程作分母。"
        "差值以左减右计算，比例单位为百分点。方括号为场景配对 Bootstrap 95% 百分位区间，跨种子时先对各 Seed 配对差等权平均。"
        "这类区间仅反映给定训练种子下的场景不确定性。种子标准差采用三个差值的样本标准差。正/负次数按差值符号计，零单列在总数之外。",
        "### 主终点及辅助横轴",
        table(["横轴","对照","Seed 1 / 2 / 3","均差与场景区间","种子标准差","正 / 负"],
              ((AXES[axis],k,*mean_detail(a(k,axis))) for axis in AXES for k in PAIRS)),
        table(["运行","同全车转移量 %","同首生提交量 %","同更新 %","同训练时间 %","同墙钟 %"],
              ((g,*(f(area.loc["all_agents","all","primary",k,"full",g].safe_success_normalized) for k in AXES))
               for g in GROUPS if g!="A1")),
        table(["对照","Seed","同全车转移量","同墙钟","同首生提交量"],
              ((k,i,*(ci(delta.loc["all_agents","all","primary",axis,"full",k,i])
                       for axis in ("agent_transitions","wall_seconds","first_life_transitions")))
               for k in PAIRS for i in (1,2,3))),
        "三个配对使用完全相同的积分范围。逐 Seed 和逐抽样验证 D−R = (B−R) + (D−B)，见[数值残差](analysis/area_identity.csv)。"
        "B−R 涵盖真实起点重新编码、读出和三步想象等整体变化。B−A 才对应风险跨步路径关闭时单独开启收益跨步反传，仅有 Seed 1。",
        "![按全车转移计的学习曲线](figures/vehicle_transitions.png)",
        "![按墙钟计的学习曲线](figures/wall_time.png)",
        "R、B、D 的细线为每个 Seed，粗线为各方法共同覆盖区间内同横轴插值的三 Seed 平均。A1 虚线为单次运行。灰线或灰带标记 100K 更新节点或其在各运行中的横轴范围。",
        "### 固定时间段的归一化曲线面积",
        table(["更新 K","对照","无事故到达差","事故车率差","无事故超时率差","长途安全到达差"],
              ((desc,k,*(ci(a(k,"step",segment),m) for m in ("safe_success","incident","dnf")),
                ci(means.loc["all_agents","≥100","primary","step",segment,k]))
               for segment,desc in (("early","0–100"),("late","100–300")) for k in PAIRS)),
        table(["Seed","100–300K D−B 安全到达差","事故车率差","无事故超时率差"],
              ((i,*(ci(delta.loc["all_agents","all","primary","step","late","D-B",i],m)
                     for m in ("safe_success","incident","dnf"))) for i in (1,2,3))),
        table(["Seed 1 对照","0–100K","100–300K","0–300K","300K 终点"],
              ((k,*(ci(delta.loc["all_agents","all","mechanism","step",seg,k,1])
                    for seg in ("early","late","full")),ci(q(k,1))) for k in MECH)),
        "0–100K 显式乘子为零。100–300K 包括首次有效反馈前的短区间，真实首次激活另由训练记录报告。300K 仍处于课程爬升期。",
        "![按更新次数的学习曲线](figures/driving.png)",
        "![事故、无事故超时和长途表现](figures/driving_safety.png)",
        "### 首次与持续达标",
        "以下每格为首次达标 / 连续三个评估节点达标时第三节点的更新号，单位 K。未达者保留，不删失。"
        "达标时的全车转移、墙钟、事故车率、无事故超时率、长途安全到达率与事故率见[阈值逐条记录](analysis/thresholds.csv)。",
    ]
    levels=(60,70,80,85,90)
    def crossing(g,j):
        v=threshold.loc[g,"first",j]
        w=threshold.loc[g,"confirmed",j]
        return " / ".join(str(int(z.step/1000)) if z.attained else "未达" for z in (v,w))
    out += [
        table(["运行",*(str(j)+"%" for j in levels)],((g,*(crossing(g,j) for j in levels)) for g in GROUPS)),
        table(["方法","种子数",*(str(j)+"% 达标数" for j in levels)],(
            (g,1 if g=="A" else 3,*(" / ".join(str(reached.loc[g,k,j].attained) for k in ("first","confirmed"))
                                      for j in levels)) for g in METHODS)),
        "## 真实首生驾驶结果",
        "安全到达、发生事故、无事故超时三类互斥且穷尽。事故指首生期间至少一次碰撞或出界，即使后来到达仍归为事故。"
        "长途定义为初始目标距离 ≥100 米，指定圈外指起点在目标半径外的指定车。",
        "### 固定集关键节点与后期表现",
        table(["运行","50K","100K","150K","200K","250K","300K","末五点 %","峰值 % @ K"],(
            (g,*(f"{x(g,t=t).safe_success_rate:.2%}" for t in range(50000,300001,50000)),
             f"{r.safe_success_mean5:.2f} ± {r.safe_success_sd5:.2f}",
             f"{r.safe_success_peak:.2f} @ "+"/".join(str(int(float(t))//1000) for t in str(r.safe_success_peak_steps).split(",")))
            for g in GROUPS for r in [late.loc["all_agents","all",g]])),
        "末五点为 260K、270K、280K、290K 和 300K，报告同一条曲线五个节点均值与总体标准差。峰值不用于选择主模型。"
        "三个互斥结局、其他驾驶指标的逐节点数据见[学习曲线](learning_curve.csv)。",
        table(["300K","无事故到达","事故车","无事故超时","长途安全到达","≥200m 安全到达","指定车","指定圈外"],(
            (g,safe(v),f"{v.n_incident} ({v.incident_rate:.2%})",f"{v.n_dnf} ({v.dnf_rate:.2%})",safe(x(g,"≥100")),
             safe(x(g,"≥200")),safe(x(g,scope="target_all")),safe(x(g,scope="target_outside")))
            for g in GROUPS for v in [x(g)])),
        table(["300K","总到达","碰撞","出界","总超时","持续停车","速度 m/s","路线完成度","总里程 km"],(
            (g,*(f"{v[k+'_rate']:.2%}" for k in ("success","collision","offroad","timeout","long_stationary")),
             f(v.average_speed),f"{v.route_completion:.2%}",f(v.distance_km)) for g in GROUPS for v in [x(g)])),
        table(["初距 m",*GROUPS],((band,*(f"{x(g,band).n_safe_success}/{x(g,band).n}" for g in GROUPS))
                                for band in ("<25","25–50","50–100","100–150","150–200","≥200"))),
        "分档含左端点。格中为无事故到达数 / 首生车数。复评和完整分档见[距离表](analysis/distance_strata.csv)。",
        "### 配对差与种子差异",
        table(["300K 指标","对照","Seed 1 / 2 / 3","均差与场景区间","种子标准差","正 / 负"],
              ((label,k,*mean_detail(s(k),field)) for field,label in (
                  ("safe_success","安全到达"),("incident","事故车"),("dnf","无事故超时"),
                  ("collision_per_km","碰撞/km"),("offroad_per_km","出界/km"))
               for k in PAIRS)),
        table(["固定集对照","Seed","全车安全到达","长途安全到达","指定车安全到达","指定圈外安全到达"],
              ((k,i,*(ci(q(k,i,scope=scope,band=band)) for scope,band,_ in TARGETS))
               for k in PAIRS+MECH for i in ((1,2,3) if k in PAIRS else (1,)))),
        table(["D−B 安全到达差","各 Seed 最小差","三 Seed 均差","末五点均差"],
              ((label,f"{s('D-B',scope=scope,band=band).safe_success_min:+.2f}",
                ci(s("D-B",scope=scope,band=band)),ci(s("D-B",kind="mean5",scope=scope,band=band)))
               for scope,band,label in TARGETS)),
        "未预定可接受降幅。最小差按整个 Seed 的估计值取最小，维持能力尚未确定。区间覆盖零不能证明等效。"
        "逐 Seed 场景区间和描述汇总见[配对表](analysis/paired_comparisons.csv)与[跨种子汇总](analysis/paired_summary.csv)。",
        "### 三类结局逐车转移",
        "固定集 300K。按箭头左侧模型的原结局分列，每格依次是转成无事故到达、事故车、无事故超时的车辆数。三个原结局的九项计数合计 1,802 辆。",
    ]
    def change(k,i,before):
        return " / ".join(str(matrix.loc[k,i,before,after]["count"]) for after in CATEGORIES)
    out += [
        table(["起点 → 终点","Seed","原安全到达","原事故车","原无事故超时","净变化 安全 / 事故 / 无事故超时"],
              ((k[2]+" → "+k[0],i,*(change(k,i,j) for j in CATEGORIES),
                " / ".join(f"{q(k,i)[m+'_net']:+.0f}" for m in ("safe_success","incident","dnf")))
               for k in ("D-B","D-R","B-R") for i in (1,2,3))),
        "净变化来自配对车辆的转移，不能用于推算每一类具体流向。其他节点、长途和两套复评见[结局矩阵](analysis/transition_matrices.csv)。",
        "### 事故暴露与长途通行",
        "同类型连续事故帧合并为一个事件。先按首生首个事故类型列数，后续事件按类型另算。按每一类型分别从第一次起算的重复事件另见分层表。"
        "每公里事件以车队事件总数除以总里程，个别车辆可贡献多起。事故车率的每辆车至多计一次。",
        table(["300K","首事故 碰撞 / 出界","其后 碰撞 / 出界","碰撞 / km","出界 / km","合计 / km"],(
            (g,f"{r.first_incident_collision} / {r.first_incident_offroad}",f"{r.repeat_incident_collision} / {r.repeat_incident_offroad}",
             f(r.collision_per_km),f(r.offroad_per_km),f(r.events_per_km)) for g in GROUPS for r in [x(g)])),
        "剩余 3 秒和 1 秒对应执行 60 与 80 个动作后。已到达含带事故到达，未到达的事故车在首生仍有效时保留在途。"
        "下表每个时限列为已到达数 / 在途数、在途余距中位数（米）、在途速度中位数（m/s）。"
        "停车为速度低于 0.5 m/s 持续至少 3 秒。余距与速度完整分位、即时低速车辆数见[时限记录](analysis/long_deadline.csv)。",
    ]
    def snapshot(g,t):
        v=deadlines.loc["fixed",g,"≥100",300000,t]
        return f"{int(v.n_reached)} / {int(v.n_active)}，{f(v.get('distance_p50',np.nan))}，{f(v.get('speed_p50',np.nan))}"
    out += [
        table(["300K 长途","剩余 3 秒","剩余 1 秒","持续停车数","平均车速 P10 / P50 / P90"],(
            (g,snapshot(g,3),snapshot(g,1),r.n_long_stationary," / ".join(f(r[f"average_speed_p{p}"]) for p in (10,50,90)))
             for g in GROUPS for r in [x(g,"≥100")])),
        "### 历史场景复评",
        table(["场景集","组别","全车无事故到达","事故车率","无事故超时率","长途无事故到达","碰撞 / 出界事件每公里"],
              ((label,g,safe(v),f"{v.incident_rate:.2%}",f"{v.dnf_rate:.2%}",safe(x(g,"≥100",c=c)),
                f"{v.collision_per_km:.2f} / {v.offroad_per_km:.2f}") for c,label in SETS.items() if c!="fixed"
               for g in GROUPS for v in [x(g,c=c)])),
        table(["300K 场景集","对照","全车安全到达差","事故车率差","无事故超时率差","长途安全到达差"],(
            (label,k,*(ci(s(k,c),m) for m in ("safe_success","incident","dnf")),ci(s(k,c,band="≥100")))
            for c,label in SETS.items() for k in PAIRS)),
        "表中复评分别按各自 256 个场景配对重采样，与固定集分开解释。详见[复评表](analysis/generalization.csv)、"
        "[归一化面积](analysis/area.csv)、[面积配对](analysis/area_comparisons.csv)、[面积跨种子汇总](analysis/area_summary.csv)和[末五点](analysis/driving_stability.csv)。"
    ]
    dest=ROOT/"reports/driving.md"
    dest.parent.mkdir(exist_ok=True)
    dest.write_text("\n\n".join(out)+"\n")
