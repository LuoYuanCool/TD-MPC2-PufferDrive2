"""Assemble the frozen experiment results from completed analyses."""
import json,re
from pathlib import Path
from datetime import datetime
import pandas as pd
from driving_report import ROOT,table,ci,subset,atomic_write_text
from coord_stats import read,save,OUT
def resources():
    res=[]
    def add(name,t,scope,count,updates=0):
        res.append(dict(name=name,seconds=t,unit=scope,quantity=count,updates=updates))
    add('M1 固定状态',read('analysis/m1_timing.json')['fixed_seconds'],'离线状态查询',4096*16)
    x=[read(f'analysis/m2_closed/{k}000.json') for k in [260,280,300]]
    add('M2 三节点临时策略闭环',sum(z['elapsed_seconds'] for z in x),'临时版本世界步',sum(z['temporary_world_steps'] for z in x))
    y=read('analysis/m3/runtime.json')
    add('M3 冻结策略重放',y['wall_seconds'],'全车转移',y['total_transitions'])
    add('M4 混合策略',read('analysis/crossplay/timing.json')['mixed_s'],'焦点车首生转移',sum(read(f'analysis/crossplay/{k}.json')['first_life_transitions'] for k in ['250_300','300_250']))
    t=read('analysis/risk/summary.json')
    add('M5 纯干预',t['last_invocation_seconds'],'全车转移',t['agent_steps'])
    add('M5 统计',t['stats_seconds'],'首动作分支',t['forks'])
    z=read('analysis/m6/summary.json')
    add('M6 冻结表示读出',z['fit_total_s'],'训练决策帧',767974,z['offline_updates'])
    add('M6 首动作',z['forks']['fork_seconds'],'焦点车有效转移',z['forks']['native_target_steps'])
    add('M6 参数匹配与闭环',z['actor_matches_s'],'临时版本数',9)
    add('驾驶汇总与配对重采样',read('analysis/driving_timing.json')['seconds'],'抽样次数',20000)
    save(pd.DataFrame(res),'offline_compute')
    return '\n\n'.join([table('研究|秒|计量|数量|独立读出拟合更新',
      [(r['name'],f"{r['seconds']:.2f}",r['unit'],f"{r['quantity']:,}",r['updates']) for r in res]),
      'M1 的训练时分组和 M2 的 75 次临时 Adam 更新耗时已随 R 计入训练循环。上述冻结策略评估及离线研究部分并行，交互口径各异，不能把耗时或样本直接相加。读出只供 M6 分析。'])
def details():
    d=pd.read_csv(OUT/'distance_strata.csv')
    pair=pd.read_csv(OUT/'paired_comparisons.csv')
    fleet=subset(d,cohort='fixed',scope='all_agents')
    ref=subset(fleet,step=250000,band='all',model='R').iloc[0]
    def at(g,band='all',k=300000):return subset(fleet,model=g,band=band,step=k).iloc[0]
    def diff(name,band='all',metric='safe_success',cohort='fixed',kind='endpoint'):
        return ci(subset(pair,cohort=cohort,scope='all_agents',band=band,comparison=name,kind=kind).iloc[0],metric)
    groups=list('RGWABCI')
    for group in groups:
        for k in range(255000,300001,5000):
            assert (ROOT/group/'checkpoints'/f'step-{k:08d}.pt').is_file()
        assert (ROOT/group/'checkpoints/resume.pt').is_file()
    points=[]
    for g in groups:
        a=at(g)
        l=at(g,'≥100')
        points.append(dict(group=g,n_safe=int(a.n_safe_success),long_safe=int(l.n_safe_success),
                 safe92=bool(a.n_safe_success>=1658),long93=bool(l.n_safe_success>=253),
                 collision=bool(a.collision_rate<=.045),offroad=bool(a.offroad_rate<=.02),
                 timeout=bool(a.timeout_rate<=.03),stable=bool((a.safe_success_rate-ref.safe_success_rate)>=-.01)))
    meta=pd.read_csv(OUT/'compute.csv')
    dur=(datetime.fromisoformat(meta.finish.iloc[-1])-datetime.fromisoformat(meta.start_config.iloc[0])).total_seconds()
    out=dict(formal_updates=int(meta.updates.sum()),seed=1,formal_seconds=dur,models=points,
         all_targets=[x['group'] for x in points if all(list(x.values())[3:])],
         groups=groups,common_checkpoint='shared/checkpoints/resume_250k.pt',pre_revision_excluded=True)
    (OUT/'conclusions.json').write_text(json.dumps(out,indent=2))
    info=[f'从公共前缀进入训练循环到 I 完成评估，共 {dur/3600:.2f} 小时。正式预算为 400,000 次新增在线更新。各组以首生起点距离划分中短途与长途，分组信息不进入部署观测。'
          '主终点固定为 300K。全车安全到达指每辆车首生期间到达且全程无碰撞、无出界。一次训练 Seed 1，区间均限于对应场景总体，不能按多训练种子解释。',
          ('六项预设目标均达成的分支为 '+ '、'.join(out['all_targets'])+'。') if out['all_targets'] else '七个正式分支均未同时满足六项预设目标。',
          '### 主要干预在三套场景的结果',
          table('安全到达差 pp|固定全车|固定长途|固定中短途|复评一全车|复评二全车|末五点全车',
           [(n,diff(n),diff(n,'≥100'),diff(n,'<100'),diff(n,cohort='independent'),diff(n,cohort='fresh'),('无匹配五点' if n.endswith('-V8-A') else diff(n,kind='mean5')))
            for n in ['G-R','G-W','G-B','A-R','B-R','C-A','I-R','I-C','(R-A)-(I-C)']+[g+'-V8-A' for g in groups]])]
    return '\n\n'.join(info)

def build():
    intro=(ROOT/'reports/findings.md').read_text()
    texts=[intro,details(),(ROOT/'reports/design.md').read_text()]
    def section(s):return (ROOT/f'reports/{s}.md').read_text().strip()
    m=section('coordination')
    fm,gw=m.split('## 梯度协调与置换对照')
    gw,perf=gw.split('## 计算量与恢复状态')
    texts.extend([fm,section('m2_closed'),section('m3'),section('m3_all'),section('crossplay'),section('risk'),
                  '## 梯度协调与置换对照'+gw,section('driving'),section('m6'),
                  '## 计算量与恢复状态'+perf,resources(),
                  '## 产物索引',
                  '训练入口与恢复方法见 [RUN.md](RUN.md)。正式权重以各分支 checkpoints/step-xxxxxxxx.pt 保存，final.pt 为 300K 终点，resume.pt 含完整续训状态。共同起点位于 [shared/checkpoints](shared/checkpoints/)。',
                  '[学习曲线](learning_curve.csv) · [分层驾驶数据](analysis/distance_strata.csv) · [同场景配对区间](analysis/paired_comparisons.csv) · [跨时段差值](analysis/temporal_comparisons.csv) · [结局矩阵](analysis/transition_matrices.csv) · [训练干扰](analysis/m1_matched.csv) · [Adam 边际影响](analysis/m2_actual.csv) · [安全方向](analysis/risk/) · [可微展开](analysis/m6/)'])
    text='\n\n'.join(x.strip() for x in texts)+'\n'
    missing=[p for p in re.findall(r'\]\(([^)]+)\)',text) if '://' not in p and not (ROOT/p).exists()]
    if missing: raise FileNotFoundError(missing)
    atomic_write_text(ROOT/'REPORT_CV10.md',text)
    print('REPORT_CV10.md',len(text),'characters',text.count('!['),'figures')
if __name__=='__main__':build()
