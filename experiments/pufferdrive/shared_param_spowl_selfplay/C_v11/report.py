"""Produce the C_v11 final report from complete paired files only."""
from pathlib import Path
import json
from driving_tables import render,render_readout,ci,index,COHORTS
from telemetry import summarize,describe

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'analysis'

def findings(m):
    pairs=index('paired_comparisons','cohort','scope','band','kind','comparison')
    areas=index('area_comparisons','band','axis','comparison')
    cars=index('distance_strata','cohort','scope','band','step','model')
    def diff(key,band='all',cohort='fixed',kind='endpoint'):
        return pairs[cohort,'all_agents',band,kind,key]
    def n(g,k='safe_success',band='all',step=300000):
        return int(cars['fixed','all_agents',band,str(step),g]['n_'+k])
    def direction(x,k='safe_success'):
        if float(x[k+'_low'])>0: return 1
        if float(x[k+'_high'])<0: return -1
        return 0
    def judge(x):
        return {1:'有正向差异',0:'区间含零，尚不能确定优劣',-1:'有负向差异'}[direction(x)]
    def replicate(key):
        signs=[direction(diff(key,cohort=c)) for c in COHORTS]
        if len(set(signs))==1 and signs[0]!=0:
            return '三套场景的区间均支持'+('正向' if signs[0]>0 else '负向')+'差异'
        return '三套场景未一致确认同方向的非零差异'
    def rate(g): return f'{n(g):,}/1,802（{n(g)/1802:.2%}）'
    def gap(g,k):return f'{n("D",k)-n(g,k):+d}'
    def paired(g):
        x=diff('D-'+g)
        return (f'相对 {g}，D 无事故到达差 {ci(x)} 个百分点，{judge(x)}。'
                f'事故车 {gap(g,"incident")} 辆，无事故超时 {gap(g,"dnf")} 辆，持续停车 {gap(g,"long_stationary")} 辆，'
                f'均速差 {ci(x,"average_speed")} m/s，长途安全到达差 {ci(diff("D-"+g,"≥100"))} 个百分点。')
    inter='D-B-C+A'
    activation=m.active_fraction
    share='、'.join(f'{g} {activation[g]:.1%}' for g in 'RDABC')
    if activation.min()>=.5:
        participation=(f'D 实际安全与收益梯度范数均值分别为 {m.loc["D","safety_applied"]:.5f} 和 '
                       f'{m.loc["D","reward_applied"]:.5f}，排除了安全项极少生效的解释。')
    else:
        participation='部分分支安全乘子激活不足一半，需结合实际施加的安全梯度判断可辨识范围。'
    def area(k):
        return '、'.join(f'{ci(areas["all",a,k])}' for a in ('first_life_transitions','wall_seconds'))
    references=('D-V8-A','D-V10-I')
    replace=all(direction(diff(k,cohort=c))==1 for k in references for c in COHORTS)
    decision=('安全到达率支持进一步验证 D，替代前还需复验事故率与多种子稳定性。' if replace else
              '建议保留 V8-A 驾驶基线与 V10-I 安全对照，暂不以 D 替代其中任一模型。')
    flow=index('transition_matrices','cohort','scope','band','source','destination','initial','final')
    def moved(before,after):
        return int(flow['fixed','all_agents','all','A@300K','D@300K',before,after]['count'])
    head=[
        '# C_v11　驾驶收益和首次事故风险通过隐空间动力学反传的闭环结果',
        f'**1. 联合反传改善了双侧截断对照的通行能力，尚未证明超过原局部更新。** 300K 时 D 安全到达 {rate("D")}，A 为 {rate("A")}，R 为 {rate("R")}。'+paired('A')+paired('R'),
        f'**2. 两侧贡献与交互。** 固定集安全到达的收益主效应 {ci(diff("reward_main"))} 个百分点，'
        f'安全主效应 {ci(diff("safety_main"))} 个百分点。交互按固定集、复评一、复评二依次为 '
        +'、'.join(ci(diff(inter,cohort=c)) for c in COHORTS)+' 个百分点。'+replicate(inter)+'。'
        '各分支分别学习、采样，整体闭环交互可以与单次更新的梯度可加性同时成立。',
        f'**3. 想象目标和动力学路径。** 双侧 stop 相对局部更新 A−R 为 {ci(diff("A-R"))} 个百分点。'
        f'完整跨步路径 D−A 为 {ci(diff("D-A"))} 个百分点，{replicate("D-A")}。'
        f'乘子激活比例为 {share}。{participation}'
        'A−R 还包含真实观测重新编码、在线读出和采样流的变化，无法把差异单独归给事件概率估计或某个网络。',
        f'**4. 同等增量下的收益。** 按相同新增首生转移、相同墙钟计算的区间平均安全到达率差，'
        f'D−A 依次为 {area("D-A")} 个百分点，D−R 依次为 {area("D-R")} 个百分点。'
        f'固定集终点 D−V8-A 为 {ci(diff("D-V8-A"))}，D−V10-I 为 {ci(diff("D-V10-I"))} 个百分点。{decision}'
        '结论只适用于单个训练种子从 250K 到 300K 的续训，无法判断从零训练是否加速。',
        '**5. 下一轮只验证一个问题。** 从多个独立训练种子各自的共同 250K 起点出发，已有收益跨步反传时，再开启风险跨步反传（D−B），'
        '能否稳定降低事故率，同时保持长途与全车无事故到达率？本轮三套场景里 D 的事故车占比都比 B 低，无事故超时占比却都更高。',
        '## 关键结果的解释',
        f'**救回了哪些车。** 逐车从 A 对到 D，原来无事故超时的 {n("A","dnf")} 辆中，'
        f'{moved("clean_timeout","safe")} 辆转为安全到达，{moved("clean_timeout","incident")} 辆转为事故，'
        f'{moved("clean_timeout","clean_timeout")} 辆仍无事故超时。原来发生事故的车辆另有 {moved("incident","safe")} 辆转为安全到达。'
        f'反向损失中有 {moved("safe","incident")} 辆转为事故，{moved("safe","clean_timeout")} 辆转为无事故超时。'
        f'固定集事故率差为 {ci(diff("D-A"),"incident")} 个百分点。证据主要支持减少超时，不能把净增的安全到达数等同于避免事故数。',
        f'**长途代价。** 相比 R，D 在长途车中事故从 {n("R","incident","≥100")} 辆降到 {n("D","incident","≥100")} 辆，'
        f'无事故超时从 {n("R","dnf","≥100")} 辆增到 {n("D","dnf","≥100")} 辆，差 {ci(diff("D-R","≥100"),"dnf")} 个百分点。'
        f'两组长途均无持续停车的车辆。仅看最远的 26 辆车，安全到达从 {n("R",band="≥200")} 降到 {n("D",band="≥200")}，'
        '这一小组占长途净损失的大部分。样本有限，不能推断所有远途车辆都有同样变化。'
        f'相对 V8-A，D 全车事故率差 {ci(diff("D-V8-A"),"incident")}，无事故超时率差 {ci(diff("D-V8-A"),"dnf")} 个百分点。',
        f'**负交互如何解读。** 关闭收益跨步路径时，开启风险跨步路径（C−A）的安全到达差为 {ci(diff("C-A"))} 个百分点。'
        f'开启收益路径后，同一开关（D−B）的差为 {ci(diff("D-B"))} 个百分点。'
        f'在风险路径已经开启时，收益路径仍带来 {ci(diff("D-C"))} 个百分点的提升。'
        f'D−B 在三套场景中的无事故超时率差依次为 '+ '、'.join(ci(diff('D-B',cohort=c),'dnf') for c in COHORTS) +
        ' 个百分点。主效应是两种开关条件的平均，不能把风险主效应直接当作 B 上增加风险反传的收益。'
        f'D 中两条跨步梯度的平均夹角为 {m.loc["D","angle_deg_temporal"]:.1f}°。闭环负交互不能直接证明两条梯度彼此抵消，'
        '还可能涉及策略改变后的访问分布、PID 反馈及安全到达率的上限。',
        f'**终点、末段和全程。** R 与归档 V10-I 在固定集各节点及两套复评的三类结局逐车一致。'
        f'D 在 260K 时仅有 {n("D",step=260000):,} 辆安全到达，R 为 {n("R",step=260000):,}。'
        f'末五点 D−R 回升到 {ci(diff("D-R",kind="mean5"))} 个百分点，事故率差为 {ci(diff("D-R",kind="mean5"),"incident")} 个百分点。'
        '末段表现较好与共同时间范围内曲线面积较低可以同时成立。末五点共用同一训练轨迹，用作辅助分析，主要判断仍基于预定的 300K。',
    ]
    return '\n\n'.join(head)

def main():
    m,r=summarize()
    assert sum(r.updates)==250000 and sum(r.readout_updates)==200000
    assert len(list(ROOT.glob('*/evaluations/*/default_actor.json')))==51
    assert sum(len(list((ROOT/k).glob('*/*/default_actor.json'))) for k in ('independent','fresh'))==10
    body='\n\n'.join([findings(m),render(),describe(m,r),render_readout()])
    path=ROOT/'REPORT_CV11.md'
    tmp=path.with_suffix('.md.partial')
    tmp.write_text(body+'\n')
    tmp.replace(path)
    print('Report complete',path)

if __name__=='__main__':
    main()
