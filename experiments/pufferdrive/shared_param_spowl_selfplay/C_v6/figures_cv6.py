"""Render C_v6 charts from archived per-vehicle and cluster-paired results only."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from analysis_cv6 import ROOT,OUT,ROUTES,FLEETS,DISTANCES,STEPS

F=ROOT/"figures"
COLORS={"C_v4":"#666b82","Global":"#17769d","Deadline":"#d36726","2B-PPO":"#238763"}
NAMES=dict(zip(FLEETS,["C_v4","Global","Deadline","2B-PPO"]))
STYLES=dict(zip(FLEETS,["s","o","D","^"]))
plt.rcParams.update({"font.sans-serif":["Noto Sans CJK SC","Noto Sans CJK JP","WenQuanYi Zen Hei","DejaVu Sans"],"axes.unicode_minus":False,
                     "axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#aac2c5","axes.labelcolor":"#233142",
                     "axes.titleweight":"bold","axes.titlepad":12,"text.color":"#162a43","axes.titlesize":13,
                     "xtick.color":"#394959","ytick.color":"#394959","figure.dpi":125,
                     "legend.frameon":False,"font.size":10,"savefig.facecolor":"white"})


def chart(rows,cols,w,h):
    fig,axes=plt.subplots(rows,cols,figsize=(w,h),layout="constrained",squeeze=False)
    for ax in axes.flat:
        ax.grid(axis="y",alpha=.35,color="#aac2c5")
        ax.set_axisbelow(True)
    return fig,axes.flat


def save(fig,name):
    fig.savefig(F/(name+".png"),dpi=175,bbox_inches="tight",pad_inches=.18)
    plt.close(fig)


def line(ax,model,x,y,**kw):
    ax.plot(x,y,label=model,c=COLORS[model],marker=STYLES[model],lw=2.2,ms=5,**kw)


def learning(fleet):
    for spec,file in [([("safe_success_rate","全车无事故到达率")],"01_learning"),
                      ([("collision_rate","碰撞率"),("offroad_rate","出界率"),("timeout_rate","超时率")],"02_safety")]:
        fig,axes=chart(1,len(spec),8 if len(spec)==1 else 12,4.2)
        for ax,(col,title) in zip(axes,spec):
            for model in FLEETS:
                d=fleet.loc[fleet.model.eq(model)].sort_values("step")
                if model!="2B-PPO":line(ax,model,d.step/1000,d[col])
                else:ax.axhline(d.iloc[0][col],ls="--",color=COLORS[model],label="2B-PPO 参考")
            ax.set_xticks([50,100,150,200])
            ax.set_xlabel("正式更新次数（千）")
            ax.set_title(title)
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        axes[0].legend(fontsize=9,ncol=2 if len(spec)==1 else 1,loc="best")
        save(fig,file)


def by_distance(dd):
    bands=list(DISTANCES)[:6]
    sub=dd[(dd.step==200000)&dd.band.isin(bands)]
    labels=[f"{k}\n{n} 辆" for k,n in zip(bands,sub[sub.model.eq("Global")].set_index("band").loc[bands,"n"])]
    for spec,name in [([("safe_success_rate","分初距无事故到达率")],"03_distance"),
                      ([("average_speed_legacy","全程均速（m/s，历史口径）"),("end_goal_distance","末端余距（m）")],"04_speed_distance")]:
        fig,axes=chart(1,len(spec),9 if len(spec)==1 else 13,4.6)
        for ax,(col,title) in zip(axes,spec):
            for j,model in enumerate(FLEETS):
                part=sub[sub.model.eq(model)].set_index("band").loc[bands]
                ax.bar(np.arange(len(bands))+(j-1.5)*.2,part[col],.182,label=model,color=COLORS[model])
            ax.set_xticks(np.arange(len(bands)),labels,fontsize=9)
            ax.set_xlabel("初始直线距离（m）")
            ax.set_title(title)
            if col.endswith("_rate"):
                ax.set_ylim(0,1.14)
                ax.yaxis.set_major_formatter(PercentFormatter(1))
        axes[0].legend(ncol=4,fontsize=9,loc="upper left")
        save(fig,name)


def planners(p):
    fig,axes=chart(1,2,11.5,4.6)
    x=np.arange(3)
    for j,model in enumerate(FLEETS[:3]):
        part=p[p.model.eq(model)].set_index("mode").loc[["target_default","target_reward_mppi","target_safe_mppi"]]
        axes[0].bar(x+(j-1)*.24,part.safe_success_rate,.22,label=model,color=COLORS[model])
        z=part.iloc[1:]
        v=z.diff_pp.to_numpy(float)
        axes[1].errorbar(np.arange(2)+(j-1)*.18,v,
                         yerr=np.vstack([v-z.pp_ci_low.to_numpy(float),z.pp_ci_high.to_numpy(float)-v]),
                         color=COLORS[model],fmt=STYLES[model],capsize=5,lw=1.75,ms=6)
    axes[0].set_xticks(x,["Actor","Reward MPPI","Safe MPPI"])
    axes[0].set_ylim(0,1)
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].legend(ncol=3,fontsize=9,loc="upper center")
    axes[0].set_title("圈外目标车无事故到达率（224 辆）")
    axes[1].set_xticks([0,1],["Reward MPPI","Safe MPPI"])
    axes[1].axhline(0,c="#596a7a",lw=1,ls="--")
    axes[1].set_title("相比同路线 Actor 的差值与 95% CI")
    axes[1].set_ylabel("百分点")
    save(fig,"10_mppi")


def pareto_chart(fleet):
    fig,axes=chart(1,2,12,5)
    for ax,key,title in zip(axes,["collision_rate","offroad_rate"],["碰撞率","出界率"]):
        for model in FLEETS:
            d=fleet[fleet.model.eq(model)].sort_values("step")
            ax.scatter(d[key],d.safe_success_rate,color=COLORS[model],marker=STYLES[model],s=58,label=model)
            for i,r in enumerate(d.itertuples()):
                if pd.notna(r.step):
                    ax.annotate(str(int(r.step/1000))+"K",(getattr(r,key),r.safe_success_rate),
                                xytext=(4,5 if i%2==0 else -12),textcoords="offset points",color=COLORS[model],fontsize=8)
        frontier=fleet.sort_values([key,"safe_success_rate"],ascending=[True,False])
        front=frontier[frontier.safe_success_rate>frontier.safe_success_rate.cummax().shift(fill_value=-1)]
        ax.step(front[key],front.safe_success_rate,where="post",color="#315e66",alpha=.6,ls="--",lw=1.2)
        ax.yaxis.set_major_formatter(PercentFormatter(1));ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.set_xlabel(title+"（越低越好）")
        ax.set_ylabel("无事故到达率（越高越好）")
        ax.margins(x=.14,y=.18)
        ax.set_title(title+"与通行表现")
    axes[0].legend(loc="best",ncol=2,fontsize=9)
    save(fig,"11_pareto")


def generalization(df):
    p=df[(df.scope=="all_agents")&df["mode"].isin(["default_actor","all_ppo"])&
         ((df.step==200000)|(df.model=="2B-PPO"))]
    cohorts=p.cohort.unique()
    labels={"fixed":"固定验证","independent":"C_v5 复评","fresh":"新增测试"}
    fig,axes=chart(1,3,12.6,4)
    for ax,key,title in zip(axes,["safe_success_rate","collision_rate","offroad_rate"],["无事故到达","碰撞","出界"]):
        for j,model in enumerate(FLEETS):
            sub=p[p.model.eq(model)].set_index("cohort").loc[cohorts]
            ax.bar(np.arange(len(cohorts))+(j-1.5)*.21,sub[key],.19,label=model,color=COLORS[model])
        ax.set_xticks(np.arange(len(cohorts)),[labels[c]+"\n"+str(p[p.cohort.eq(c)].iloc[0].n)+" 辆" for c in cohorts],fontsize=9)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_title(title+"率")
    axes[0].legend(loc="upper center",ncol=2,fontsize=8)
    axes[0].set_ylim(0,1.1)
    save(fig,"12_generalization")


def figures(df,fleet,dd,planning):
    learning(fleet)
    by_distance(dd)
    planners(planning)
    pareto_chart(fleet)
    generalization(df)


def reward_plot():
    traces=pd.read_csv(OUT/"reward_validation_steps.csv")
    colors={"DDR-v3":COLORS["C_v4"],"Global":COLORS["Global"],"Deadline":COLORS["Deadline"]}
    fig,axes=chart(2,2,11.2,7.2)
    for j,(case,name) in enumerate([("long_brake_to_10","121 m 任务，从 20 m/s 减速"),("short_accel","40 m 任务，从 10 m/s 加速")]):
        part=traces[traces["case"].eq(case)]
        for scheme,color in colors.items():
            d=part[part.route.eq(scheme)]
            # Use only the changing-speed segment, sort by speed, preserve the native outputs.
            d=d.drop_duplicates("speed_mps").sort_values("speed_mps")
            axes[j].plot(d.speed_mps,d.progress,lw=2.3,c=color,label=scheme)
            axes[j+2].plot(d.speed_mps,d.drive+d.speed,lw=2.3,c=color,label=scheme)
        axes[j].set_title(name)
        axes[j].set_ylabel("单步进度项")
        axes[j+2].set_ylabel("单步 drive + speed")
        for ax in (axes[j],axes[j+2]):
            ax.set_xlabel("车速（m/s）")
    axes[0].legend(ncol=3,fontsize=9)
    save(fig,"06_reward")
