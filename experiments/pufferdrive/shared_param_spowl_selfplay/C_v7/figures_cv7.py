"""C_v7 figures using only completed evaluation tables and already logged updates."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
F = ROOT/"figures"
INK, MID, GRID = "#132B42", "#455E73", "#D9E2E9"
STYLE = {
    "Global": ("#46566D","s","--"), "2B-PPO": ("#697478",None,":"),
    "A": ("#9C5092","v","-"), "B": ("#B57905","^","-"),
    "C": ("#00785F","D","-"), "D": ("#165BC4","o","-"),
    "R": ("#C43A25","P","--"), "S": ("#663FAD","X","-."),
}
LABEL = {"Global":"Global", "2B-PPO":"冻结 2B-PPO", **{k:k for k in "ABCDRS"}}
THEME = {"font.sans-serif":["Noto Sans CJK SC","Noto Sans CJK JP","DejaVu Sans"],
         "axes.unicode_minus":False, "font.size":11, "axes.spines.top":False, "axes.spines.right":False,
         "axes.edgecolor":GRID, "axes.axisbelow":True, "xtick.color":MID,"ytick.color":MID,
         "xtick.major.size":0,"ytick.major.size":0,"axes.titleweight":"bold","axes.titlepad":10,
         "text.color":INK,"axes.labelcolor":MID,"axes.titlecolor":INK,"legend.frameon":False}


def save(fig, stem):
    out = F/(stem+".png")
    tmp = out.with_suffix(".partial")
    fig.savefig(tmp,format="png",facecolor="white",dpi=180)
    tmp.replace(out)
    plt.close(fig)


def axes_grid(title, names, cols, height):
    fig, axs = plt.subplots(2, cols, figsize=(13.5, height))
    fig.subplots_adjust(left=.068,right=.98,bottom=.15,top=.79,hspace=.45,wspace=.22)
    fig.text(.04,.94,title,fontsize=19,weight="bold",va="center")
    handles = [Line2D([],[],color=c,marker=m,ms=5,ls=ls,lw=2,label=LABEL[group])
               for group,(c,m,ls) in STYLE.items() if group in names]
    if handles:
        fig.legend(handles=handles,ncol=len(handles),loc="upper left",bbox_to_anchor=(.033,.904),
                   handlelength=2.8,columnspacing=1.55)
    for ax in axs.flat:
        ax.grid(axis="y",color=GRID,lw=.7)
        ax.tick_params(pad=6)
    fig.text(.525,.065,"累计正式梯度更新次数（千次）",ha="center",color=MID)
    return fig,axs.flat


def line(ax,group,x,y,training=False):
    color,marker,style = STYLE[group]
    ax.plot(x,y,color=color,ls=style,lw=2.2 if group in "CD" else 1.65,
            marker=marker,ms=5,markevery=max(1,len(x)//10) if training else 1,
            markeredgecolor="white",markeredgewidth=.5)


def learning():
    rows = pd.read_csv(ROOT/"analysis/distance_strata.csv")
    rows = rows[(rows.cohort=="fixed") & (rows.scope=="all_agents")]
    # The identical 100K fork is not a measured R/S update.
    active = [k for k,df in rows.groupby("model") if k not in ("R","S") or df.step.max()>100000]
    fig,axes = axes_grid("固定场景中的无事故到达率与初始目标距离",active,2,8.8)
    for ax,band,title in zip(axes,["all","<50","50–100","≥100"],
                             ["全部首生车辆","短途  ·  <50 m","中途  ·  50 至 <100 m","长途  ·  ≥100 m"]):
        sub = rows[rows.band==band]
        ax.set_title(f"{title}    （{int(sub.n.iloc[0]):,} 辆）",loc="left")
        for group in STYLE:
            part = sub[sub.model==group].sort_values("step")
            if part.empty or group not in active:
                continue
            if group=="2B-PPO":
                ax.axhline(part.safe_success_rate.iloc[0],color=STYLE[group][0],ls=":",lw=1.8)
            else:
                line(ax,group,part.step/1000,part.safe_success_rate)
        ax.set_xticks(np.arange(50,int(rows.step.max()/1000)+1,50))
        ax.set_xlim(44,rows.step.max()/1000+6)
        lo,hi = sub.safe_success_rate.min(),sub.safe_success_rate.max()
        margin = max(.025,.09*(hi-lo))
        ax.set_ylim(max(0,lo-margin),min(1.01,hi+margin))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=1 if hi-lo<.12 else 0))
    fig.text(.04,.017,"固定 256 场景，按首生车辆等权。各图纵轴独立。R、S 共用 Global 100K 起点。冻结 PPO 仅作参考。",color=MID,fontsize=10)
    save(fig,"learning_curve")


def telemetry():
    rows = []
    for group in "ABCDRS":
        path = ROOT/group/"logs/training.jsonl"
        if not path.exists():
            continue
        with path.open() as file:
            for text in file:
                if not text.endswith("\n"):
                    continue
                row = json.loads(text)
                step = row["gradient_updates"]
                if step%2000==0:
                    rows.append(dict(model=group,step=step,**row["metrics"],**row["grad_diag"]))
    return pd.DataFrame(rows)


def saturation():
    rows = []
    for r in pd.read_csv(ROOT/"learning_curve.csv").itertuples():
        if r.scope!="all_agents" or r.model not in tuple("ABCDRS") or (r.model in ("R","S") and r.step==100000):
            continue
        d = pd.read_csv(ROOT.parent/r.source,usecols=["longitudinal_saturation_frames","episode_length"])
        value = d.longitudinal_saturation_frames.sum()/d.episode_length.sum()
        rows.append(dict(model=r.model, step=r.step, sat=value))
    return pd.DataFrame(rows,columns=["model","step","sat"])


def stability():
    df = telemetry()
    if df.empty:
        return
    sat = saturation()
    if "g_task" in df:
        df["task_ratio"] = df.g_task / (df.g_drive + 1e-8)
    fig,axes = axes_grid("在线训练稳定性与 Actor 梯度",df.model.unique(),3,8.4)
    panels = [("value_loss","奖励价值网络损失"), ("pi_scale","Actor 价值归一化尺度"),
              ("sat","验证集纵向动作饱和率"), ("task_ratio","任务梯度范数 / 过程梯度范数"),
              ("cos_drive_task","过程与任务梯度余弦"), ("grad_ratio_rho_g","加权安全梯度 / 奖励梯度")]
    for ax,(key,title) in zip(axes,panels):
        ax.set_title(title,loc="left",fontsize=12.5)
        data = sat if key=="sat" else df
        if key in data:
            for group,part in data.dropna(subset=[key]).groupby("model"):
                part = part.sort_values("step")
                y = part[key] if key=="sat" else part[key].rolling(5,min_periods=1).median()
                line(ax,group,part.step/1000,y,training=key!="sat")
        if not ax.lines:
            ax.text(.5,.5,"等待首个评估节点",ha="center",color=MID,transform=ax.transAxes)
        if key=="cos_drive_task":
            ax.axhline(0,color=MID,lw=.9)
            ax.set_ylim(-1.04,1.04)
        elif key=="sat":
            ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
            if ax.lines:
                ax.set_ylim(max(0,sat.sat.min()-.03),min(1.01,sat.sat.max()+.03))
        else:
            if key in ("grad_ratio_rho_g","task_ratio"):
                if ax.get_ylim()[1] > 10:
                    ax.set_yscale("symlog",linthresh=.1)
                if ax.get_ylim()[1] > .9:
                    ax.axhline(1,color=MID,lw=.9,ls=":")
                top = max(.05,ax.get_ylim()[1])
                ax.set_ylim(-min(.005,.03*top),top)
            else:
                ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        xmax = max(df.step.max()/1000,10)
        if xmax>100:
            ax.axvline(100,color=MID,ls=":",lw=.9)
        ax.set_xlim(0,xmax*1.025)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6,integer=True))
    fig.text(.04,.017,"每 2K 记录一次，取最近 5 次中位数。R、S 无任务头。竖线标记 100K 安全预算标定。饱和率按首生帧统计纵向动作绝对值 >0.95 的比例。",color=MID,fontsize=10)
    save(fig,"training_stability")


def paired():
    df = pd.read_csv(ROOT/"analysis/paired_comparisons.csv")
    df = df[(df.cohort=="fixed") & (df.scope=="all_agents")].set_index("comparison")
    labels = [(f"{m}@200K - {n}@200K",f"{m} − {n}","200K") for m,n in
              (("A","Global"),("B","A"),("C","B"),("D","C"),("R","S"),("R","Global"))]
    labels += [("D@300K - C@300K","D − C","300K"), ("D@mean - C@mean","D − C","末五点均值"),
               ("Global@200K - Global@100K","Global 200K − 100K","历史")]
    fig = plt.figure(figsize=(13.5,7.4))
    fig.text(.04,.93,"无事故到达率的同场景配对差",fontsize=19,weight="bold")
    fig.text(.04,.865,"固定集 1,802 辆首生车    /    点为前者减后者的百分点差，横线为 95% 置信区间",color=MID)
    ax = fig.add_axes([.305,.195,.377,.565])
    ax.set_ylim(len(labels)-.5,-.5)
    ax.yaxis.set_visible(False)
    for spine in ("left","bottom"):
        ax.spines[spine].set_visible(False)
    ax.axvline(0,color=MID,lw=1.1)
    ax.grid(axis="x",color=GRID,lw=.7)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6,symmetric=True))
    trans = ax.get_yaxis_transform()
    for x,t in [(-.68,"比较节点"),(-.41,"模型对照"),(1.08,"差值及 95% CI"),(1.63,"净增车辆")]:
        ax.text(x,-.91,t,weight="bold",transform=trans,ha="left",color=MID,va="center")
    for i,(pair,title,when) in enumerate(labels):
        if i in (6,8):
            ax.plot([-.69,1.81],[i-.5,i-.5],lw=.8,color=GRID,transform=trans,clip_on=False)
        for x,t in [(-.68,when),(-.41,title)]:
            ax.text(x,i,t,ha="left",va="center",transform=trans)
        if pair not in df.index:
            ax.text(1.08,i,"尚未完成配对",color=MID,transform=trans,va="center")
            continue
        r = df.loc[pair]
        color = "#00785F" if r.low>0 else "#BE4428" if r.high<0 else "#646E83"
        ax.plot([r.low,r.high],[i,i],color=color,lw=2.3,solid_capstyle="round")
        ax.plot(r.pp,i,marker="o",ms=8,color=color,mec="white",mew=.9)
        ax.text(1.08,i,f"{r.pp:+.2f}  [{r.low:+.2f}, {r.high:+.2f}]",va="center",transform=trans,color=color)
        ax.text(1.75,i,f"{r.net:+.1f}" if when=="末五点均值" else f"{r.net:+.0f}",va="center",ha="right",transform=trans)
    width = max(abs(x) for x in ax.get_xlim())
    ax.set_xlim(-width,width)
    ax.set_xlabel("无事故到达率差（百分点）",labelpad=8)
    fig.text(.04,.045,"按场景配对重采样 20,000 次。末五点为 200K 至 300K 每隔 25K 的均值，复用相同场景抽样。区间仅反映 Seed 1 的场景不确定性。",color=MID,fontsize=10)
    save(fig,"paired_effects")


def main():
    F.mkdir(exist_ok=True)
    with plt.rc_context(THEME):
        learning()
        stability()
        paired()


if __name__=="__main__":
    main()
