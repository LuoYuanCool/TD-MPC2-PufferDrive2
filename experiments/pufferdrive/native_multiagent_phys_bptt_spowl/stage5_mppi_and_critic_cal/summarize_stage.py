import argparse
import numpy as np
from base import OUT,CFG,read,save

def label(phase,kind,h):return f'{phase}_{kind}_h{h}'
def requested(post):
    variants=['a1_actor_h3']+(['post_actor_h3'] if post else [])
    for phase in ['a1','pre']+(['post'] if post else []):
        variants.extend(label(phase,k,h) for k in ('implicit','P0','P1') for h in (3,5))
    return variants

def metrics(rows):
    result={}
    for r in rows:
        key=(r['scenario_id'],r['target_track_id'])
        assert key not in result
        steps=r['steps']
        p={k:float(r[k]) for k in ('success','safe_success','collision_rate','offroad_rate','timeout_rate','episode_cost','initial_discounted_cost','ddr_episode_return','native_episode_return','average_speed','route_completion')}
        def arr(k):return np.asarray([s[k] for s in steps])
        for name,value in [('slow_fraction',arr('speed')<CFG['eval']['low_speed_mps']),('stop_fraction',arr('speed')<CFG['eval']['stopped_mps']),('actor_l2',arr('actor_l2')),('avg_accel',arr('accel')),('pred_ctg',arr('pred_cost')),('pred_budget_pass',arr('pred_cost')<=CFG['cost_limit'])]:
            p[name]=float(value.mean())
        if 'ap' in steps[0]:
            for k in ('ap','adm','fallback','n_improved'):p[k]=float(arr(k).mean())
        result[key]=p
    return result

def pooled(rows):
    steps=[s for r in rows for s in r['steps']]
    cols=['accel','actor_l2','speed','pred_cost']
    res={}
    for k in cols:
        ar=np.asarray([s[k] for s in steps]);res[k]=dict(mean=ar.mean(),p5_p25_p50_p75_p95=np.percentile(ar,[5,25,50,75,95]).tolist())
    res['raw_budget_pass']=sum(s['pred_cost']<=CFG['cost_limit'] for s in steps)/len(steps)
    res['raw_slow']=sum(s['speed']<2 for s in steps)/len(steps)
    res['raw_stopped']=sum(s['speed']<.2 for s in steps)/len(steps)
    if 'ap' in steps[0]:
        for k in ['ap','adm','fallback','n_improved']:res[k]=float(np.mean([s[k] for s in steps]))
    return res

def analyze(post):
    all_rows={};summary={};per={};ids=None;outside=None
    for name in requested(post):
        saved=sorted((OUT/'data'/name).glob('*.json'))
        if len(saved)!=16:raise ValueError(f'{name}: {len(saved)}/16 shards')
        d=[r for f in saved for r in read(f)]
        z=metrics(d);sub={key for key,r in zip(z,d) if r['start_goal_distance']>=2}
        assert len(z)==len(d)==256 and len(sub)==224
        if ids is None:ids=set(z);outside=sub
        assert set(z)==ids and sub==outside
        per[name]=z;summary[name]={}
        for suffix,keys in [('all',ids),('outside',outside)]:
            rr=[r for r in d if (r['scenario_id'],r['target_track_id']) in keys]
            summary[name][suffix]=dict(scene_mean={k:float(np.mean([z[id0][k] for id0 in sorted(keys)])) for k in next(iter(z.values()))},step_pooled=pooled(rr))
    comparisons=[]
    for h in (3,5):
        for phase in ('a1','pre')+(('post',) if post else ()):
            for kind in ('implicit','P0','P1'):
                name=label(phase,kind,h)
                comparisons.append((name,'post_actor_h3' if phase=='post' else 'a1_actor_h3'))
            comparisons.extend((label(phase,'P1',h),label(phase,kind,h)) for kind in ('P0','implicit'))
        if post:
            comparisons.extend((label('post',k,h),label('pre',k,h)) for k in ('implicit','P0','P1'))
    paired={}
    for suffix,keys in [('all',ids),('outside',outside)]:
        keys=sorted(keys);n=len(keys)
        rng=np.random.default_rng(CFG['seed'])
        # Each row represents one paired scene draw. Reuse draws for all outcomes.
        weights=rng.multinomial(n,np.full(n,1/n),size=20000).astype(float)/n
        for one,two in comparisons:
            one_row,two_row=per[one][keys[0]],per[two][keys[0]]
            cols=sorted(one_row.keys()&two_row.keys())
            diff=np.array([[per[one][key][c]-per[two][key][c] for c in cols] for key in keys])
            bounds=np.percentile(weights@diff,[2.5,97.5],axis=0)
            result={c:dict(delta=float(m),lo=float(lo),hi=float(hi)) for c,m,(lo,hi) in zip(cols,diff.mean(0),bounds.T)}
            paired.setdefault(one+' - '+two,{})[suffix]=result
    save(OUT/'results/closed_loop_summary.json',dict(models=summary,paired=paired,replicates=20000,pairing='scenario_id,target_track_id; whole scenes with replacement; single frozen training seed'))

def md_table(names,header,rows):
    names.append('| '+' | '.join(header)+' |');names.append('|'+'---|'*len(header))
    names.extend('| '+' | '.join(map(str,r))+' |' for r in rows);names.append('')

def report():
    d=read(OUT/'results/closed_loop_summary.json');models=d['models'];pairs=d['paired'];gate=read(OUT/'results/gate_a.json')
    audit=read(OUT/'results/planner_terminal_audit.json')
    dr=read(OUT/'results/cal_val_input_drift.json');counts=read(OUT/'results/collection.json')
    def delta(key,scope,field,scale=1):
        c=pairs[key][scope][field];return f"{scale*c['delta']:+.3f} [{scale*c['lo']:+.3f}, {scale*c['hi']:+.3f}]"
    def percent(x):return f'{100*x:.2f}%'
    def fmt(x):return '—' if x is None else f'{x:.3f}'
    m='a1_P1_h3 - a1_P0_h3';actor='a1_P1_h3 - a1_actor_h3'
    passed=gate['passed'];severe=[k for k,v in audit['models'].items() if v['severe_ood']]
    gb=read(OUT/'gate_b/results/step4_4_decision.json') if passed else None
    first=['1. 两个分片分别记录 5、18 条空干预差异。前缀动作差为零，逐条原始回报差已被旧记录器替换。批内非零差的数值或轨迹根因不可辨识。',
           '2. H=3 下 P1 对 P0、Actor 的目标外无事故到达率配对差分别为 '+delta(m,'outside','safe_success',100)+' 和 '+delta(actor,'outside','safe_success',100)+' 个百分点。',
           '3. 零阶 Gate A '+('通过' if passed else '未通过')+'。候选末端触发预设失准标记的模型为 '+('、'.join(severe) or '无')+'。一阶 Gate B '+('，'.join(k+' '+v['status'] for k,v in gb['gates'].items()) if gb else '依协议未执行')+'。',
           '4. '+('H=3 校准后相对校准前 P1-SPOWL 无事故到达率变化为 '+delta('post_P1_h3 - pre_P1_h3','all','safe_success',100)+'（256）与 '+delta('post_P1_h3 - pre_P1_h3','outside','safe_success',100)+'（224）个百分点。' if passed else 'Gate A 未通过，按协议停在校准与末端审计，A2-Post 未执行。')+'Actor RL 更新 0 次。']
    ls=['# C 阶段闭环规划与 Critic 校准','',*first,'','## 共同场景闭环评估','']
    for scope,n in [('all',256),('outside',224)]:
        ls+=['### '+str(n)+' 场景','']
        out=[]
        for tag,record in models.items():
            row=record[scope]['scene_mean'];r=record[scope]['step_pooled']
            out.append([tag,*[percent(row[k]) for k in ['success','safe_success','collision_rate','offroad_rate']],*[fmt(row[k]) for k in ['episode_cost','initial_discounted_cost','ddr_episode_return','average_speed','route_completion']],percent(r['raw_slow']),percent(r['raw_stopped']),fmt(r['actor_l2']['mean']),fmt(r.get('ap')),fmt(r.get('adm')),fmt(r.get('fallback'))])
        md_table(ls,['策略','到达','无事故到达','碰撞','出界','事件代价','折扣代价','DDR','m/s','路线完成度','<2 m/s','<0.2 m/s','动作偏移 L2','AP','ADM','回退'],out)
    ls+=['低速与停车按实际执行步统计。加速度采用 Classic 物理量 4 × 纵向控制，单位 m/s²。动作偏移使用同一真实观测上的确定性 Actor。AP 表示有合格改进候选的规划迭代比例，ADM 表示最终执行提案的比例。完整配对区间、加速度分位数、预测预算通过率与两种汇总口径见 results/closed_loop_summary.json。','',
         'H=3，P1 相对 P0 的全场景平均速度变化 '+delta(m,'all','average_speed')+' m/s，路线完成度变化 '+delta(m,'all','route_completion')+'，停车步占比变化 '+delta(m,'all','stop_fraction',100)+' 个百分点。','',
         '## 校准和候选末端','',f'按场景隔离的确定性与随机采集量为 {counts}。优化仅使用确定性回合。每个超时末端均从 C 观察器读取重置前的真实观测，保留软目标尾值。下表以实测剩余回报为参照，超时之后的真实回报未观测。含目标尾值的估计、分层误差和相关系数见 results/gate_a.json。','']
    table=[]
    for v in ['pre','post']:
        r=gate['cohorts']['det'][v]['observed']['real']
        table.append([v,fmt(r['all']['reward']['bias']),fmt(r['all']['cost']['bias']),fmt(r['all']['reward']['spearman']),fmt(r['all']['cost']['spearman']),fmt(r['timeout']['cost']['pearson']),str([round(x,3) for x in r['timeout']['cost_pearson_ci']]),percent(r['all']['prediction_budget_pass_rate'])])
    md_table(ls,['Critic','Q 偏差','代价偏差','Q 秩相关','代价秩相关','超时代价 Pearson','场景 95% CI','预测预算通过'],table)
    table=[]
    for k,v in audit['models'].items():
        c=v['decomposition']['cost'];q=v['decomposition']['reward']
        table.append([k,v['live'],fmt(q['critic_error']['mae']),fmt(q['model_added_error']['mae']),fmt(c['critic_error']['mae']),fmt(c['model_added_error']['mae']),fmt(v['ranking']['reward']['top1_regret']),fmt(v['ranking']['cost']['top1_regret']),str(v['safe_confusion']['predicted_safe_observed_unsafe'])])
    md_table(ls,['末端模型','存活前缀','真实末端 Q MAE','状态引入 Q MAE','真实末端 C MAE','状态引入 C MAE','Q Top-1 regret','C Top-1 regret','误判安全数'],table)
    ls+=['48 个校准留出场景中，各模型交叉评分同一批精英与非精英三步前缀。三步结束后统一由冻结确定性 Actor 接管。分解可加的是有符号误差；分项 MAE 不相加。完整的末端分解、Kendall、Spearman、误判分母及严重失准标记见 results/planner_terminal_audit.json。','',
        '真实确定性校准留出轨迹上，P1 对 P0 的 H=3 输入误差 MAE 降幅为 Q '+fmt(dr['all']['reward']['mae_reduction'])+'、Cost Value '+fmt(dr['all']['cost']['mae_reduction'])+'。','',
        '固定 256 个验证场景只用于闭环评估。置信区间反映同一训练种子下的场景差异。']
    if not passed:ls+=['','建议暂缓使用该 Critic 指导规划或一阶更新。']
    elif severe:ls+=['','候选末端存在明显失准，A2-Post 仅作为闭环诊断，不据此认定 Critic 可可靠指导规划。']
    if gb and any(v['status']!='PASS' for v in gb['gates'].values()):ls+=['','保留零阶安全规划路线，放弃当前一阶 Critic-BPTT。']
    (OUT/'REPORT_STAGE5_MPPI_CRITIC.md').write_text('\n'.join(ls)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--post',action='store_true');p.add_argument('--report',action='store_true');a=p.parse_args()
    analyze(a.post)
    if a.report:report()

