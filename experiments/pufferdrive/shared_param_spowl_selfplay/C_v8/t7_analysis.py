"""Scenario-paired summaries of the fixed real-state gradient probe."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
DIR=ROOT/'analysis'
S='short_mid'
L='long'
H='shared'
def estimate(d,draws):
    scope=d.scope.iat[0]
    if scope==H:
        keys=['drive','task','time','success','combined']
        for k in tuple(keys):
            d[k+'_neg']=(d[k]<0).astype(float)
            keys.append(k+'_neg')
    else:
        keys=list(d.loc[:,'p':'time_action_norm'].columns)
        for k in ('chain_residual','actor_chain_residual','high_n','middle_n'):
            keys.remove(k)
        d['negative']=(d['drive_task_cos']<0).astype(float)
        keys+=['negative']
    y=d[keys].values
    w=np.ones_like(y)
    if scope!=H:
        for c,k in enumerate(keys):
            if k in ('drive_task_cos','negative','p_time_cos','drive_eff') or k.endswith('_norm') and 'action' not in k:continue
            denominator={'p_initial':'vehicles','sg_initial':'vehicles','p_part_high':'high_n','p_part_middle':'middle_n'}.get(k,'n')
            w[:,c]=d[denominator].values
    w[~np.isfinite(y)]=0
    xy=np.nan_to_num(y)*w
    def div(x,y):
        return np.divide(x,y,out=np.full_like(x,np.nan),where=y>0)
    return keys,div(xy.sum(0),w.sum(0)),div(draws@xy,draws@w)

def bounds(rows):
    keep=np.isfinite(rows).any(axis=0)
    a=np.full((2,rows.shape[1]),np.nan)
    if keep.any(): a[:,keep]=np.nanquantile(rows[:,keep],[.025,.975],axis=0)
    return a

def analyse(hist):
    files=sorted((DIR/'t7').glob('D0_*.csv' if hist else '*.csv'))
    df=pd.concat([pd.read_csv(p,dtype={'scenario_id':str}) for p in files],ignore_index=True)
    allsc=np.sort(df[df.scenario_id!='all'].scenario_id.unique())
    draws=np.random.default_rng(20261119).multinomial(len(allsc),np.full(len(allsc),1/len(allsc)),size=20000).astype('f8')
    summary=[]; compare=[]; aggregate=[]
    for scope in [L,S,H]:
        result={}
        r=df[df.scope==scope]
        ids=np.sort(r.scenario_id.unique())
        x=draws[:,np.searchsorted(allsc,ids)].copy()
        for (group,step),table in r.groupby(['group','step']):
            d=table.set_index('scenario_id').loc[ids].copy()
            keys,mu,bs=estimate(d,x)
            tag=f'{group}@{step//1000}'
            result[tag]=(mu,bs)
            row=dict(group=group,step=step,label=tag,scope=scope,scenes=len(d),states=d.n.sum(),vehicles=d.vehicles.sum())
            lo,hi=bounds(bs)
            for k,a,b,c in zip(keys,mu,lo,hi):
                row.update({k:a,k+'_lo':b,k+'_hi':c})
            if scope!=H:
                row.update(identity_max=d.chain_residual.max(),actor_residual_max=d.actor_chain_residual.max())
            summary.append(row)
        pairs=[('D0@300','D0@275'),('D0@300','D0@200')]
        if not hist:
            pairs+=[(f'C@{k}',f'D0@{k}') for k in (0,50,100,150,200,225,250,275,300)]
            pairs+=[('C@300','C@200'),('C@300','C@275'),('R@300','D0@300')]+[(g+'@300','R@300') for g in 'EAB']
        for a,b in pairs:
            u,v=result[a]; t,w=result[b]
            lo,hi=bounds(v-w)
            for k,ma,mb,l,h in zip(keys,u,t,lo,hi):
                compare.append(dict(scope=scope,contrast=a+' - '+b,metric=k,left=ma,right=mb,delta=ma-mb,lo=l,hi=h))
    report=pd.DataFrame(summary).set_index(['scope','label'])
    report.to_csv(DIR/'t7_summary.csv')
    pd.DataFrame(compare).to_csv(DIR/'t7_paired.csv',index=False)
    gl=df[df.scope=='global'][['group','step','drive','task','time','success','combined']].copy()
    gl.to_csv(DIR/'t7_global.csv',index=False)
    cols=['D0@0','D0@50','D0@200','D0@275','D0@300']
    if not hist: cols+=['C@0','C@50','C@200','C@275','C@300','R@300','E@300','A@300','B@300']
    a=report.loc[L,'states'].iat[0]; b=report.loc[S,'states'].iat[0]; c=report.loc[H,'scenes'].iat[0]
    lines=['## T7　相同真实输入上的共享策略梯度','',
           f'固定 D0@275K 默认闭环的 {a+b:,.0f} 个真实决策状态，按首生初距分为 <100 m（{b:,.0f} 帧）与 ≥100 m（{a:,.0f} 帧）。首次事故动作保留，后继帧不参与此任务诊断。各模型使用自己的编码器和均值策略。观察的是相同输入下策略的动作变化，同一状态的车辆和时序不拆分重采样。','',
           '过程价值固定为五头独立解码后的均值。任务价值使用起点幅度 m 和相同的已存 RunningScale。对收益上升方向，成功部分为 m U ∇P，时间部分为 m P ∇U。模型保持 eval，以 autograd.grad 读取梯度，没有参数或归一化状态更新。本探针隔离两种价值，训练中随机采样、熵和成本梯度另见训练遥测。','',
           '### 相同长途输入上的动作和任务得分','',
           '|模型 / 千次更新|初始 P|初始 S|全部 P|全部 S|P>99%|高 P 成功梯度|中间 P 成功梯度|时间梯度纵向分量|纵向动作|动作偏移 L2|',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    def val(x):return f'{x:.5g}' if np.isfinite(x) else '—'
    for k in cols:
        d=report.loc[(L,k)]
        lines.append('|'+k+'|'+'|'.join(val(d[t]) for t in ('p_initial','sg_initial','p','sg','p_high','p_part_high','p_part_middle','time_accel','longitudinal','act_l2'))+'|')
    lines+=['','初始 P、S 按车辆，全部 P、S 及动作指标按状态等权。偏移参照 D0@275K 的真实动作。高 P 指 P>0.99，中间 P 指 0.01≤P≤0.99。分层梯度为对应成功分量在归一化二维动作上的范数均值，分层内任务难度可能不同。纵向分量正值仅代表局部提高纵向指令可增加该分量，推进与安全收益以原生分支干预为准。','',
            '### 共享 Actor 参数梯度','',
            f'每个场景内先对同距离层的有效帧求平均再求导。前六个数值列为长途场景等权均值，跨距离余弦仅在同时含两种任务的 {c} 个场景上计算。括号内给出负余弦场景比例，方括号为 20,000 次整场景配对重采样的 95% 区间。纵向 / 横向动作空间及按帧加权的全局梯度另存。','',
            '|组别|过程原始|过程有效|任务|成功分量|时间分量|过程与任务|长短任务余弦|长短合并价值余弦|','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for k in cols:
        d=report.loc[(L,k)]; s=report.loc[(H,k)]
        lines.append('|'+k+'|'+'|'.join(val(d[t]) for t in ('drive_norm','drive_eff','task_norm','success_norm','time_norm'))+
                     f'|{d.drive_task_cos:.3f} ({d.negative:.1%})|{s.task:.3f} [{s.task_lo:.3f}, {s.task_hi:.3f}] ({s.task_neg:.1%})|{s.combined:.3f} ({s.combined_neg:.1%})|')
    lines+=['',f'逐状态链式分解的最大残差为 {report.identity_max.max():.3g}。初始化时过程价值梯度若为零，其余弦占位值 0 不作方向解释。负余弦表示局部竞争，是否造成实际损失需结合 E 与 R 的闭环对照。','',
            '[分层估计和区间](analysis/t7_summary.csv) · [配对差](analysis/t7_paired.csv) · [全局向量夹角](analysis/t7_global.csv) · [逐场景](analysis/t7/)',
            '','![任务梯度与距离分层](figures/t7_conflict.png)']
    (ROOT/'reports/t7.md').write_text('\n'.join(lines)+'\n')
    fig,axes=plt.subplots(2,2,figsize=(11,7),layout='constrained')
    for ax,(scope,k,label) in zip(axes.flat,[(L,'drive_task_cos','Drive vs task, long'),(H,'task','Short/mid vs long, task'),(L,'success_norm','Success gradient norm, long'),(L,'time_norm','Time gradient norm, long')]):
        for g,v in report.loc[scope].reset_index().groupby('group'):
            if g not in ['D0','C','E','R']: continue
            t=v[v.step>=150000]
            x=t.step.to_numpy()/1e3
            ax.plot(x,t[k],'.-',label=g)
            if g in ['D0','C']:ax.fill_between(x,t[k+'_lo'].to_numpy(),t[k+'_hi'].to_numpy(),alpha=.1)
        ax.set_title(label);ax.grid(alpha=.2);ax.set_xlabel('Updates (k)')
        if 'norm' not in label:ax.axhline(0,color='gray',lw=.6)
    axes[0,0].legend(ncol=2)
    fig.savefig(ROOT/'figures/t7_conflict.png',dpi=160)
    print('T7',int(a+b),c,'paired scenarios. Max chain residual',report.identity_max.max())
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--history',action='store_true')
    analyse(parser.parse_args().history)
