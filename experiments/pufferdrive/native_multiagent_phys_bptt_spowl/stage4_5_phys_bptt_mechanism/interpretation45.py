"""Write the decision using the primary settings frozen before native outcomes."""
from protocol import CACHE, DESIGN, RES, read
from report45 import fmt, interval, get_index
import numpy as np

def main():
    o=read(RES/"step4_5a_openloop_summary.json");b=read(RES/"step4_5b_summary.json")
    pool=read(RES/"step4_6_power_and_pool_audit.json")
    x=get_index(o["contrasts"],("target","delta","estimator","scope","contrast","metric"))
    y=get_index(b["contrasts"],("target","step_family","step_target","contrast","metric"))
    base=get_index(b["versus_original"],("direction","step_family","step_target","metric"))
    bb=get_index(b["fairness"],("direction","step_family","step_target"))
    def A(c,m,d=.05,s="all"):return x["joint_phys",d,"one",s,c,m]
    def B(c,m):return y["joint_phys","kl",.001,c,m]
    def eg(r):return r["n"]>0 and r["mean"]>0 and r["p_one_holm"]<.05
    def cell(r):return interval(r)+"，单侧 Holm p="+fmt(r["p_one_holm"])
    req=("B_minus_Random","B_minus_A","B_minus_Bd")
    labels=("P1·BPTT 对随机","P1 对 P0（两者均 BPTT）","P1 下 BPTT 对 Detached")
    pairs=(("full_native_ddr","ddr"),("full_native_cost","cost_to_go"))
    clr={}
    for a,z in pairs:
        alt=next((ar,cl) for ar,cl in pairs if ar!=a)
        neg_margin=.025 if alt[0].endswith("cost") else .015
        primary=all(eg(A(k,a)) and eg(B(k,z)) for k in req)
        sensitivity=all(A(k,a,.025)["mean"]>0 and (A(k,a,.05,"unclipped")["mean"] or 0)>0 for k in req)
        harm=any(r["hi"]<-neg_margin for k in req for r in (A(k,alt[0]),B(k,alt[1])))
        clr[z]=primary and sensitivity and not harm
    intro=("**建议锁定 joint_phys 配方，进入后续预注册独立确认。**" if any(clr.values())
           else "**建议停止将 P1·BPTT 联合物理梯度作为当前主配方推进独立确认，优先转向 on-policy Critic 校准。**")
    if not any(clr.values()):intro+=" 预定半径和共同 KL 下，收益与成本均未同时满足开环、闭环、与随机及两个因子对照的推进条件。"
    def results(extract,keys):
        tests=[(k,n,extract(k,m)) for k in req for m,n in keys]
        winners=[labels[req.index(k)]+" 的"+n for k,n,r in tests if eg(r)]
        return "，".join(winners) if winners else "0 项"
    ar=results(A,((pairs[0][0],"DDR"),(pairs[1][0],"Cost")))
    br=results(B,((pairs[0][1],"DDR"),(pairs[1][1],"Cost")))
    st1=f"**物理模型主效应。** 在主联合目标下，P1 相对 P0 的开环 DDR 差为 {cell(A('B_minus_A','full_native_ddr'))}，闭环累计 DDR 差为 {cell(B('B_minus_A','ddr'))}。对应 Cost 改善分别为 {interval(A('B_minus_A','full_native_cost'))} 和 {interval(B('B_minus_A','cost_to_go'))}。"
    st2=f"**跨时间反传。** P1 下，BPTT 相对 Detached 的开环、闭环 Cost 改善分别为 {cell(A('B_minus_Bd','full_native_cost'))} 和 {cell(B('B_minus_Bd','cost_to_go'))}。联合目标的闭环交互 I 在 DDR 和 Cost 上分别为 {cell(B('interaction','ddr'))} 和 {cell(B('interaction','cost_to_go'))}。"
    cres=[eg(B('interaction',k)) for k in ('ddr','cost_to_go')]
    st2+=(" 至少一个结局支持正交互。" if any(cres) else " 这些场景未提供经校正的闭环正交互证据。")
    d=base["B_phys/joint_phys","kl",.001,"ddr"]; c=base["B_phys/joint_phys","kl",.001,"cost_to_go"]
    s=base["B_phys/joint_phys","kl",.001,"safe_success"]
    st3=f"**从动作到 Actor。** 相对未更新 Actor，P1·BPTT 的闭环累计 DDR、折扣 Cost 改善和无事故到达率变化依次为 {interval(d)}、{interval(c)} 和 {interval(s)} 个百分点。全体 ITT 的三项主对照中达到校正门槛的结局，开环为 {ar}，闭环为 {br}。"
    if d["lo"]>0 and c["lo"]>0 and not eg(B("B_minus_Random","ddr")) and not eg(B("B_minus_Random","cost_to_go")):
        st3+=" 与原始 Actor 的两项连续结局均有正向配对信号，但与等 KL 随机方向的直接比较仍跨零。现有证据支持这一次虚拟更新改善了部分回合，尚不足以把改善归因于 P1 或跨时间反传。"
    fair=bb["B_phys/joint_phys","kl",.001]; par=bb["B_phys/joint_phys","param",.001]
    clip=next(q for q in o["clipping"] if q["target"]=="joint_phys" and q["delta"]==.05 and q["method"]=="B_phys")
    st4=f"**裁剪与更新幅度。** P1·BPTT 在主半径下有 {100*clip['clip_either']:.1f}% 的锚点发生至少一侧触边。投影后正向方向余弦均值为 {fmt(clip['raw_cos_plus']['mean'])}，真实配平后的正向半径占名义半径均值为 {fmt(clip['matched_norm_plus_over_delta']['mean'])}。参数相对步长 0.001 时该方向的 Replay KL 为 {fmt(par['replay_kl'],6)}，共同 KL 条件实测为 {fmt(fair['replay_kl'],7)}，首帧动作 RMS 为 {fmt(fair['eval_first_action_rms'],6)}。区间跨零的效应仍有方向和大小上的不确定性。"
    p=[r for r in pool["power"] if r["phase"]=="4.5B" and r["target"]=="joint_phys" and r["step_family"]=="kl" and r["step_target"]==.001 and r["contrast"]=="interaction"]
    nums=[]
    for metric,delta in (("ddr",.015),("cost_to_go",.025)):
        e=next(r for r in p if r["metric"]==metric and r["meaningful_effect"]==delta)
        nums.append(e["n_family_protected"])
    def ascount(n):return f"{n:,}" if n is not None else "无法估计"
    st5=f"**证据范围。** 结果来自一个冻结训练种子和历史机制开发场景。按实测配对 SD，后续若要以 80% 功效检测闭环交互的 0.015 DDR 或 0.025 Cost 差异，九项检验保守规划分别需 {ascount(nums[0])}、{ascount(nums[1])} 个独立场景。本轮完成的永久参数更新及 Step 4.6 干预次数均为 0。"
    (CACHE/"interpretation.txt").write_text("\n\n".join([intro,st1,st2,st3,st4,st5])+"\n")
    print(intro)
if __name__=="__main__":main()

