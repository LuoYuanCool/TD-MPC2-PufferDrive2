"""Exact path-specific TTC gradients through the unmodified physical costs."""
import json
import sys
from collections import defaultdict

import numpy as np
import torch

from common_v2 import (MASTER, OLD, OLD_500, OLD_REPLAY, REPORTS, SHARED,
                       configure_device, old_learner, text, write_json)
from calibrate_v2 import windows
from objective_v2 import ObjectiveV2, cos, install_policy, norm, vector


def trace_step(obj):
    risk=[]
    forward=obj.tensor_step
    target=type(obj.phys).costs.__code__
    def capture(frame,event,arg):
        if event=="return":
            risk.append(frame.f_locals["ttc_risk"])
        return capture
    def start(frame,event,arg):
        if event=="call" and frame.f_code is target:
            return capture
        return None
    def wrapped(*a):
        parent=sys.gettrace()
        sys.settrace(start)
        try:
            return forward(*a)
        finally:
            sys.settrace(parent)
    obj.tensor_step=wrapped
    return risk


def vectors(y,params,tr,ttc):
    groups=(tuple(tr["u"][:-1]),tuple(tr["actions"][:-1]),tuple(params))
    flat=tuple(x for g in groups for x in g)
    ordinary=vector(y,flat)
    weights=torch.autograd.grad(y,ttc,retain_graph=True,allow_unused=True)
    coef=tuple(w if w is not None else torch.zeros_like(r) for w,r in zip(weights,ttc,strict=True))
    # All occurrences of this exact ttc_risk tensor in the original objective,
    # including multiplicative and additive terms, are included by autograd.
    part=torch.autograd.grad(ttc,flat,grad_outputs=coef,retain_graph=True,allow_unused=True)
    component=torch.cat([(g if g is not None else torch.zeros_like(p)).flatten() for g,p in zip(part,flat,strict=True)])
    lens=[sum(v.numel() for v in g) for g in groups]
    return ordinary.split(lens),component.split(lens)


def measure(path,batches,old_scale):
    a=old_learner(path)
    if path==OLD_500:
        a.scale.load_state_dict(old_scale)
    install_policy(a.model,bounded=False)
    obj=ObjectiveV2(a,a.partner,a.phys)
    ttc=trace_step(obj)
    params=tuple(a.model._pi.parameters())
    out=[]
    for i,raw in enumerate(batches):
        torch.manual_seed(20261206+i)
        ttc.clear()
        terms,tr=obj.rollout_v2(raw,5,False,verify=True)
        assert len(ttc)==5 and all(t.requires_grad for t in ttc)
        active_weight=1. if path==OLD_500 else 0.
        total,channels,_=obj.losses(terms,a.scale.value.squeeze().detach(),active_weight,0.)
        # The requested TTC overlap is between the window reward and geometry.
        # The auxiliary full-Actor total additionally includes terminal/AL/entropy.
        gr,trr=vectors(channels[:-1,0].sum(),params,tr,ttc)
        gg,trg=vectors(channels[:-1,1].sum(),params,tr,ttc)
        gt,_=vectors(total,params,tr,ttc)
        out.append({k:dict(reward=norm(r),geo=norm(g),reward_plus_geo=norm(r+g),total_actor=norm(t),
                        reward_ttc=norm(rt),geo_ttc=norm(ct),reward_geo_cos=cos(r,g),ttc_cos=cos(rt,ct))
                 for k,r,g,t,rt,ct in zip(("u","a","actor"),gr,gg,gt,trr,trg,strict=True)})
    return dict(batches=out,means={space:{key:float(np.mean(v)) if v else None
                       for key in out[0][space]
                       if (v:=[o[space][key] for o in out if o[space][key] is not None]) is not None}
                                  for space in out[0]})


def report(data):
    files=("validation_actor","archived_replay_behavior")
    q={name:json.loads((SHARED/f"critic_{name}.json").read_text()) for name in files}
    tele=None
    with (OLD/"logs/telemetry.jsonl").open() as f:
        for line in f:
            row=json.loads(line)
            if (row["step"],row["type"])==(500000,"ood_and_attribution"):
                tele=row
                break
    assert tele is not None
    result=dict(critic=q,ttc=data,budget=dict(limit=.2987392118,observed_replay_actor_constraint_gap=tele["g"],
                                            predicted_expected_cost_to_go=tele["g"]+.2987392118,
                                            active_fraction=tele["frac_psi_active"],choice="policy-level expectation only"))
    path=REPORTS/"REPORT_READONLY_500K_CRITIC_AND_TTC"
    write_json(path.with_suffix(".json"),result)
    lines=["# 500K C 组只读 Critic 与 TTC 诊断","",
           "在固定 256 场景使用确定性 Actor 收集原生闭环状态，从每个状态计算到本回合结束的有限折扣 DDR 回报和事件 Cost。超时记录到真实截断，不加入 Target Bootstrap。Replay 后续动作来自历史行为策略。剩余距离为观测中的目标直线距离。",
           "", "| 数据 | 头 | Reward Q Pearson / Spearman | CostValue Pearson / Spearman | Cost MAE | Cost Bias | 危险 AUROC / PR-AUC |",
           "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    f=lambda x: f"{x:.3f}" if x is not None else "—"
    for name in files:
        for head in [f"head{i}" for i in range(1,6)]+["decoded_mean"]:
            r=q[name]["reward"][head]; c=q[name]["cost"][head]
            lines.append(f"| {name} | {head} | {f(r['pearson'])} / {f(r['spearman'])} | "
                         f"{f(c['pearson'])} / {f(c['spearman'])} | {f(c['mae'])} | {f(c['bias'])} | "
                         f"{f(c['future_event_auroc'])} / {f(c['future_event_pr_auc'])} |")
    lines += ["","场景级 Bootstrap 按场景聚类。JSON 保留各头在进度×车速层的相关系数、距离层的价值分位数、无事故成功与纯超时分布和区分率，以及头间平均和标准差。",
              f"500K Replay 只读剖析中的策略期望约束差为 {tele['g']:.6f}，预算为 0.2987392118。逐状态校准以观察到的未来折扣 Cost 为参照。",
              "", "| 权重 | 梯度空间 | Reward | Geo | Actor total | Reward TTC | Geo TTC | TTC 余弦 | Reward/Geo 余弦 |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for domain,s in data.items():
        for key,r in s["means"].items():
            lines.append(f"| {domain} | {key} | "+" | ".join(f(r[k]) for k in ("reward","geo","total_actor","reward_ttc","geo_ttc","ttc_cos","reward_geo_cos"))+" |")
    lines += ["","TTC 分量来自原函数中 TTC 中间张量的完整链式法则，覆盖驾驶回报的乘性安全门和加性惩罚。16 批样本在两权重间配对。"]
    text(path.with_suffix(".md"),"\n".join(lines)+"\n")


def main():
    configure_device()
    source=SHARED/"ttc_500k.json"
    if source.exists():
        stats=json.loads(source.read_text())
    else:
        a=torch.load(OLD_REPLAY,map_location="cpu",mmap=True,weights_only=False)
        common=list(windows(OLD_REPLAY,16,20261206))
        stats={name:measure(path,common,a["scale"]) for name,path in (("master_init",MASTER),("old_500k",OLD_500))}
        write_json(source,stats)
        print("TTC",[(x,stats[x]["means"]["actor"]) for x in stats],flush=True)
    report(stats)


if __name__=="__main__":main()
