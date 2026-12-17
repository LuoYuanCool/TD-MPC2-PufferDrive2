"""D and D+ event readouts, identical D+ trajectories and target frames."""
import json
import numpy as np
import pandas as pd
from history_replay import OLD, OUT, ROOT, SETS, paths, lines


def AP(y, p):
    """Sum precision times recall increment. Tied scores enter together."""
    assert 0<y.sum()<len(y)
    order=np.argsort(-p,kind='stable')
    ends=np.flatnonzero(np.r_[np.diff(p[order])!=0,True])
    tp=y[order].cumsum()[ends]
    return float((np.diff(np.r_[0,tp])*(tp/(ends+1))).sum()/tp[-1])


def matched(c):
    data=paths('Dplus',c)
    with np.load(data/'matched_events.npz') as f:
        x=dict(f)
    tick=x['tick']
    target=x['target']
    first=np.flatnonzero(tick==0)
    length=np.diff(np.r_[first,len(tick)])
    assert np.array_equal(target,np.flatnonzero(tick>=2))
    assert np.array_equal(tick,np.arange(len(tick))-np.repeat(first,length))
    for name in ('scenario_id','track_id'):
        assert np.array_equal(x[name],np.repeat(x[name][first],length))
    hits=x['event']>0
    previous=hits.cumsum()-hits.astype(int)
    before=previous-np.repeat(previous[first],length)==0
    start=before&hits
    keep=before[target]
    lost=start&(tick<2)
    # Every incident car marked in the old vehicle file appears exactly once.
    keys=['scenario_id','track_id']
    veh=pd.read_csv(data/'default_actor_all_vehicles.csv',dtype={'scenario_id':str})
    chk=pd.DataFrame({k:x[k][start] for k in keys+['tick']})
    saved=veh[veh.incident].set_index(keys).first_incident_tick.sort_index()
    measured=chk.set_index(keys).tick.sort_index()
    assert measured.index.equals(saved.index)
    np.testing.assert_array_equal(measured.values,saved.values)
    details=pd.DataFrame({k:x[k][lost] for k in keys+['tick','event','reached']})
    details.insert(0,'cohort',c)
    ans=dict(cohort=c,n=len(first),frames=len(tick),number_incident=int(start.sum()),
             all_depth_frames=len(target),pre_clean=int(before.sum()),common=int(keep.sum()),
             first_hits=int(start[target].sum()),missing_0=int((start&(tick==0)).sum()),
             missing_1=int((start&(tick==1)).sum()),missing_col=int((lost&(x['event']==1)).sum()),
             missing_off=int((lost&(x['event']==2)).sum()),reached=int(x['reached'][target][keep].sum()))
    out={}
    labels={'incident':hits[target],'reached':x['reached'][target],
            'clean_goal':x['reached'][target]&~hits[target]}
    saved=pd.read_csv(OLD/'brier.csv').set_index(['cohort','model','depth'])
    for model in ('D','Dplus'):
        for depth in range(3):
            n,g,acc,both=x[model][:,depth].astype(float).T
            assert np.max(np.abs(n+g+acc+both-1))<5e-6
            orig=saved.loc[(c,model,depth)]
            for name,p in [('incident',acc+both),('reached',g+both),('clean_goal',g)]:
                y=labels[name]
                assert y.sum()==orig[name+'_count']
                assert abs(np.mean((p-y)**2)-orig[name+'_brier'])<1e-10
                out[model,depth,name]=np.column_stack([y[keep],p[keep]])
    return ans,details,out


def main():
    counts, omitted, blocks=zip(*(matched(c) for c in SETS))
    counts=pd.DataFrame(counts).set_index('cohort')
    counts.loc['pooled']=counts.sum()
    counts.to_csv(OUT/'matched_counts.csv')
    omitted=pd.concat(omitted,ignore_index=True)
    omitted.to_csv(OUT/'early_incidents.csv',index=False)
    rows=[]
    for cohort,block in zip((*SETS,'pooled'),(*blocks,{k:np.concatenate([b[k] for b in blocks]) for k in blocks[0]})):
        for (model,depth,name),d in block.items():
            y,p=d.T
            rows.append(dict(cohort=cohort,model=model,depth=depth,task=name,frames=len(p),positive=int(y.sum()),
                             label_rate=y.mean(),prediction=p.mean(),brier=((p-y)**2).mean(),auprc=AP(y,p)))
    scores=pd.DataFrame(rows)
    scores.to_csv(OUT/'matched_metrics.csv',index=False)
    score=scores.set_index(['cohort','task','depth','model'])
    def values(c,k,h):
        v=[score.loc[(c,k,h,m)] for m in ('D','Dplus')]
        return f"{v[0].brier:.6f} / {v[1].brier:.6f}|{v[0].auprc:.4f} / {v[1].auprc:.4f}"
    tables=[]
    for c in (*SETS,'pooled'):
        for h in range(3):
            tables.append(f'|{c}|{h}|{values(c,"incident",h)}|{values(c,"reached",h)}|{values(c,"clean_goal",h)}|')
    summary=[]
    for c,v in counts.iterrows():
        summary.append(f'|{c}|{v.pre_clean}|{v.common}|{v.first_hits} / {v.number_incident}|{v.missing_0} / {v.missing_1}|{v.missing_col} / {v.missing_off}|{v.reached}|')

    sample=pd.read_csv(OUT/'depth_samples.csv')
    n=sample.sum().astype(object)
    for col in sample:
        if col not in ("w0","w1","w2"): n[col]=int(n[col])
    tests=json.loads((OUT/'depth_edges.json').read_text())
    assert n.n==76800==n.w0+n.w1+n.w2
    ms=pd.DataFrame([r['metrics'] for r in lines('Dplus','training')])
    assert np.allclose(ms.rd_real_contribution+ms.rd_depth1_contribution+ms.rd_depth2_contribution,ms.rd_ce)
    results=counts.loc['pooled']
    print(n,counts,scores[(scores.cohort=='pooled')].round(6),sep='\n')
    report=f"""# D+ 历史监督及首事故读出复核

Seed 1，沿用第一轮冻结模型、日志和 D+ 的 300K 首生轨迹。全程 CPU，只读取既有数据。未运行仿真或参数更新。

## 样本与监督核验

102K 至 300K 每 2K 记录一次当次更新批，100 批 × 256 个窗口 × 3 个动作，共 {n.n:,} 次目标。重复采到的目标保留次数，不能将其当作独立车辆。可用率分母包括合法末动作。

|深度|有效目标|可用率|用到窗外的有效目标|因首生历史不足而缺失|因 FIFO 截断另缺失|实际权重和|占全部目标权重|
|---|---:|---:|---:|---:|---:|---:|---:|
|H0|{n.n}|100%|0|0|0|{n.w0:.2f}|{n.w0/n.n:.3%}|
|H1|{n.h1}|{n.h1/n.n:.3%}|{n.h1_outside}|{n.no_h1_life_start}|{n.no_h1_evicted}|{n.w1:.2f}|{n.w1/n.n:.3%}|
|H2|{n.h2}|{n.h2/n.n:.3%}|{n.h2_outside}|{n.no_h2_life_start}|{n.no_h2_evicted}|{n.w2:.2f}|{n.w2/n.n:.3%}|

- 用 common@100K 存档内的 Replay 随机状态、三组各自的入池顺序和 200K、300K 环形池重建抽样。每组 5 条留存样本的 256 个首行 episode 与采集时刻、200K 和 300K 的采样随机状态、100 个日志点全池抽到近期区间的累计次数均逐项一致。D+ 各批 H0/H1/H2 个数与记录一致。记录中有 {n.terminal:,} 个终止或超时动作、{n.incident:,} 个原生事故动作。
- 主窗起点 s 左补两行。H1 可用 s−1，H2 可用 s−2 与 s−1，允许越过近期池下界，但不能越过全池下界。按每车首生 ID、同车时间戳差 16、终止和截断逐项过滤。两级预测都可用时权重为 0.5、0.25、0.25，仅 H1 可用时为 0.5、0.5、0，否则 H0 独占。100 个日志点已加权交叉熵贡献均值分别为 {ms.rd_real_contribution.mean():.6f}、{ms.rd_depth1_contribution.mean():.6f}、{ms.rd_depth2_contribution.mean():.6f}，逐批之和与记录总交叉熵一致。
- 调用原 `pilot_model.Replay.sample_with_history`、`_prepare_batch` 和 `readout.aligned_targets`，在 300K 真实存档上抽查原末批与插入边界样例的副本。旧行下界为 {tests['floor']}，最早保留首生原起点为 {tests['earliest_life_first_row']}。绝对行 999999 和 1000000 同属 episode {tests['wrap_pre_life']}。物理回卷允许连续读，过期行和新车上一行不允许。无效历史填零，模拟中途断行后权重清零。用可追踪数值替代隐变量做索引检验，按记录历史动作递推的输入和目标动作逐值一致。行 j 的输入配 j+1 行的动作、成本与终止，packed 已对齐，未再偏移。原末批 768 个目标中 H1 / H2 有 {tests['tests'][0]['h1']} / {tests['tests'][0]['h2']} 个。
- 这些证据解释了高可用率。未发现跨车、回卷或标签错位，不能按纯三步窗内上限否定 H1、H2 的记录。该核验未重新执行训练，也未声称逐步验证了未记录的梯度。

## 用干净动作前状态复算

同一 D+ 轨迹、原动作、同一目标帧，各自编码，逐帧等权。先完整复现旧表，再仅保留动作前未发生事故且三个深度都有记录的样本。含首事故动作，剔除其后帧。首生动作从 0 开始编号，0 和 1 没有完整 H2 历史。事故取 c+b，到达取 g+b，净到达取 g。AUPRC 用按同分组累计的平均精确率，未平滑。合并为帧加权描述。

|场景集|事故前含首事故帧|三深度共同帧|可评首事故 / 全部|缺失第 0 / 1 动作首事故|缺失碰撞 / 出界|可评到达|
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(summary)}

共漏掉 {len(omitted)} 辆早期首事故，占全部首事故 {len(omitted)/results.number_incident:.2%}。[逐车清单](history/early_incidents.csv)记录集合、场景、轨迹、动作序号、事故类型及是否同帧到达。

下表每格为 D / D+。Brier 越低越好，AUPRC 越高越好。

|场景集|深度|事故 Brier|事故 AUPRC|到达 Brier|到达 AUPRC|净到达 Brier|净到达 AUPRC|
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(tables)}

三套合并后，D+ 在 H0、H1、H2 的事故 Brier 均低于 D，同时事故 AUPRC 均降低。共同目标的事故率仅 0.207%，D+ 三种深度预测事故均值为 0.133%、0.146%、0.161%，D 为 0.270%、0.462%、0.678%。较小的绝对概率误差与较好的危险帧排序并不等同。D+ 到达 AUPRC 三个深度均提高，Brier 仅 H2 降低。这里各自使用本组编码器、动力学和读出。相同的实际动作来自 D+ 闭环，不能单独归因给监督或据此推断规划收益。

[逐批可用率和监督权重](history/depth_samples.csv) · [边界样例](history/depth_edges.json) · [计数](history/matched_counts.csv) · [分数和预测均值](history/matched_metrics.csv)。复算命令为 `CUDA_VISIBLE_DEVICES='' ./run.sh history_replay.py`，然后 `CUDA_VISIBLE_DEVICES='' ./run.sh history_dplus.py`。
"""
    (ROOT/'dplus_check.md').write_text(report)

if __name__=='__main__':
    main()
