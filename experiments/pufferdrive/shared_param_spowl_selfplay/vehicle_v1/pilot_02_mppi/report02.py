from stats02 import *
def fmt(a):return f'{a:.2f}'
def md(head,rows):
    return '\n'.join('|'+'|'.join(map(str,r))+'|' for r in [head,['---']*len(head),*rows])+'\n'
def abstable(d):
    rows=[]
    for v in d.itertuples():
        rows.append([v.cohort,v.label,f'{v.safe_n}/{v.n} ({v.safe:.2f}%)',*map(fmt,[v.incident,v.dnf,v.first_off,v.offroad,v.collision,v.long_stop,v.speed,v.km,v.events_per_km])])
    return md(['集合','模型','无事故到达','事故 %','净超时 %','首出界 %','任意出界 %','碰撞 %','长停 %','m/s','km','事故段/km'],rows)
def view(d,pop='all',labels=None):
    v=d[d.population==pop]
    return v if labels is None else v[v.label.isin(labels)]
def diff(p,labels=None,pop='all',metrics=('safe','incident','dnf','first_off')):
    q=view(p,pop,labels); rows=[]
    for (cohort,label),z in q.groupby(['cohort','label'],sort=False):
        z=z.set_index('metric')
        def delta(k):
            r=z.loc[k]
            return f'{r.difference:+.2f} [{r.low:+.2f}, {r.high:+.2f}]'
        rows.append([cohort,label,f"{int(z.loc['safe','net']):+d}",*map(delta,metrics)])
    names=dict(safe='无事故到达',incident='事故',dnf='净超时',first_off='首出界',offroad='出界',collision='碰撞',speed='均速 m/s',events_per_km='事故段/km')
    return md(['集合','差值','到达净增',*[names[k] for k in metrics]],rows)
def flows(t,labels=None,pop='all'):
    return md(['集合','差值','救回','损失','事故→到达','到达→事故','净超时→到达','到达→净超时','事故→净超时','净超时→事故','首碰→首出','首出→首碰'],
        [[r.cohort,r.label,r.rescued,r.lost,r.incident_to_safe,r.safe_to_incident,r.dnf_to_safe,r.safe_to_dnf,r.incident_to_dnf,r.dnf_to_incident,r.col_to_off,r.off_to_col] for r in view(t,pop,labels).itertuples()])
def duration(phase,cost):
    q=pd.read_csv(OUT/(phase+'_latency.csv'))
    x=pd.read_csv(OUT/(phase+'_scores.csv'))
    if phase=='final':x=x[x.label.str.startswith('T')]
    table=[]
    for v in cost.itertuples():
        t=q[(q.cohort==v.cohort)&(q.label==v.label)&(q.kind=='whole')&(q.batch=='all')].iloc[0]
        table.append([v.cohort,v.label,fmt(v.wall_s),fmt(v.gpu_peak_mib),v.actor_calls,v.actor_actions,v.plan_batches,v.plans,
                      *[int(i) if np.isfinite(i) else 0 for i in [v.valid_n,v.fallback_n,v.replacements]],fmt(t.p50_ms),fmt(t.p95_ms),fmt(t.vehicle_s)])
    header=['集合','模型','墙钟 s','显存 MiB','Actor 批','活车帧','规划批','规划车帧','有效','回退','更改','P50 ms','P95 ms','活车帧/s']
    latency=md(header,table)
    score=md(['集','模型','尺度','原单位风险系数','首轮异选%','异动作%','精英交集%','S−基准收益','风险差','风险扣分','净分差','净分与风险同升%','混合损失','优于基准但回退数'],
        [[v.cohort,v.label,round(v.scale,4),round(v.risk_coeff_raw,5),fmt(100*v.pool_diff),fmt(100*v.pool_action_diff),fmt(100*v.overlap),
          *[round(a,6) for a in [v.S_dr,v.S_dp,v.S_penalty,v.S_net]],fmt(100*v.pool_S_up_risk_up),round(v.gap,6),v.best_better_than_base_but_fallback] for v in x.itertuples()])
    return f"""
### 推理成本与评分

{latency}
每个合格帧使用 384 个候选隐状态转移，基准、均值和最佳已采样序列复算另用 9 个转移，共查询 131 组尾值。截止后的权重清零，张量保持固定形状。共 {int(cost.plans.sum()):,} 个有效输入行，按 64 补齐后实际计算 {int(cost.padded_rows.sum()):,} 行，对应 {int(cost.actual_hidden.sum()):,} 次隐状态转移。模型计时使用同步 CUDA 事件，规划部分含编码、搜索与重评，端到端决策从 Actor 输入到动作返回 CPU，含规划采样和传输。显存为进程内 PyTorch 峰值。单格墙钟含加载、环境及结果写出，缓存复用沿用原格计时。合计 {cost.wall_s.sum()/60:.2f} 分钟。共享 GPU 的等待会计入耗时。分批明细见 [延迟表](tables/{phase}_latency.csv) 和 [开销表](tables/{phase}_cost.csv)。

{score}
首轮同一池的 R、S 最优序列对照。精英交集除以 8。收益指 Scale(JR)，S−基准的扣分为 0.015 × ΔJP / (154/2048)。风险增加 0.01 约扣 0.001995。净分与风险同升以全部规划帧作分母。混合损失为两轮最佳采样分数减实际选中序列分数的均值，可为负。末列指存在优于基准的采样序列，但精英均值未过严格改进条件。首动作差按归一化两维最大差大于 0.00001 统计。实际动作、非零差和共同池 R 的结果见 [评分表](tables/{phase}_scores.csv) 和各格 planning.npz。
"""
def reduce_rule(p):
    table=[]
    for c in SETS:
        zz=p[(p.label=='DS-DA')&(p.cohort==c)&(p.population=='all')].set_index('metric')
        a,b=zz.loc['safe'],zz.loc['incident']
        table.append(dict(cohort=c,safe_pp=float(a.difference),safe_upper_pp=float(a.high),incident_pp=float(b.difference)))
    cut=all(r['safe_pp']<0 and r['incident_pp']>0 for r in table) and any(r['safe_upper_pp']<0 for r in table)
    return dict(end=310000 if cut else 330000,reduced=cut,source='D@300K S minus A',rule=SEARCH['reduce_rule'],proof=table)
def save(name,s):
    p=ROOT/name
    t=p.with_suffix(p.suffix+'.writing')
    t.write_text(s);t.replace(p)
def freeze():
    d,p,t,cost=summary('frozen')
    b=reduce_rule(p)
    key=['DS-DA']; guide=['DA','DS','DT']
    draw='触发' if b['reduced'] else '未触发'
    text=f"""# 300K 冻结权重闭环对照 · Seed 1

已完成 11 格正式评估，各 256 个场景，本阶段新增正式更新 0。D 三套全车 S−A 的预注册缩减条件**{draw}**，T0、T1 共同终点为 **{b['end']//1000}K**。条件要求三套全车无事故到达都下降且事故率都上升，并至少一套无事故到达差值 95% 区间上界低于 0。按场景保留同车身份进行 20,000 次有放回重采样，每次重新计算分母。区间只涉及这批场景。

## 主对照

A 是原确定性 Actor，R 是按驾驶和任务收益搜索，S 另扣剩余首生首次事故风险。DT 只给 D 的指定车开 S，周车由 D Actor 闭环响应。R 仍受原驾驶奖励和无事故终奖影响。S 无硬安全保证。下表差值单位为百分点，方括号内为配对 95% 区间。净超时指无事故未到达。事故与到达同帧归入事故。

{diff(p,key)}
{flows(t,key)}
### 长途 ≥100 m

{diff(p,key,'long')}
### 中短途

{diff(p,key,'short')}

## 各格绝对值与其他对照

{abstable(view(d))}
{diff(p,[l for l in p.label.unique() if l!='DS-DA'])}
{flows(t,[l for l in p.label.unique() if l!='DS-DA'])}

## 指定车及周车

{abstable(view(d,'target',guide))}
{diff(p,['DS-DA','DT-DA','DS-DT'],'target')}

圈外起步指定车

{abstable(view(d,'outside_target',guide))}
{diff(p,['DS-DA','DT-DA','DS-DT'],'outside_target')}

周车

{diff(p,['DT-DA','DS-DT'],'peers')}

{duration('frozen',cost)}

## 数据边界

所有比较按集合、场景、轨迹 ID 配对，并核对初始位置对应的距离、初速、车槽、重置事件及指定车标记。以车等权，每套分开统计。长途与中短途、指定车及周车、完整转移矩阵、事故类型互转和每项区间见 [车辆](tables/frozen_vehicles.csv)、[绝对结果](tables/frozen_metrics.csv)、[转移](tables/frozen_transitions.csv)、[区间](tables/frozen_paired.csv)。指定车比较中仅策略固定，周车轨迹会响应；S−R 的闭环证据限 fixed。未用结果调参或挑选其他模型。
"""
    save('frozen_report.md',text)
    path=ROOT/'budget.json'
    if path.is_file():assert json.loads(path.read_text())==b
    else:save('budget.json',json.dumps(b,ensure_ascii=False,indent=2))
    print(b)
if __name__=='__main__' and sys.argv[1]=='frozen': freeze()
def final():
    from stats02extra import pooled,intermediate,timing,statuses
    from verify02 import verify
    verify()
    d,p,t,cost=summary('final')
    end=json.loads((ROOT/'budget.json').read_text())['end']
    ag,fl=pooled()
    filt=['T1A-T0A','T0S-T0A','T1S-T1A','T1S-T0S','T1S-T0A','T0A-DA','T1A-DA']
    timing()
    text=f"""# {end//1000}K 配对续训终点 · Seed 1

T0、T1 都从原 D 的 300K 完整断点进入，T0 始终按原 Actor 采集，T1 对部分新回合用 S。A 是测评关闭规划，S 是测评每帧规划。三套场景各自按场景抽样 20,000 次，保留同场所有首生车，按总人数或总里程重算分母。下列差值为百分点及配对 95% 区间。交互按 (T1S−T1A)−(T0S−T0A) 逐次计算。

## 关规划后的主比较

{diff(p,['T1A-T0A'])}
{flows(t,['T1A-T0A'])}

### 固定集逐节点 Actor

{intermediate(end)}

### 对共同出发点的变化

{diff(p,['T0A-DA','T1A-DA'])}

## 完整四格

{abstable(view(d,'all',['T0A','T0S','T1A','T1S']))}
{diff(p,['T0S-T0A','T1S-T1A','T1S-T0S','T1S-T0A','interaction'])}
{flows(t,filt[1:])}

## 里程与事故种类

{diff(p,filt[:5],metrics=('offroad','collision','events_per_km','speed'))}

## 长途车与中短途车

≥100 m

{diff(p,filt,'long')}
小于 100 m

{diff(p,filt,'short')}

## 合并描述

{statuses(ag,fl,['DS-DA']+filt)}

[各组数据](tables/final_metrics.csv) 与 [逐车对齐](tables/final_vehicles.csv) 包含指定车与圈外指定车。各层完整 3×3 转移及首事故互转见 [转移表](tables/final_transitions.csv)，置信区间见 [配对差](tables/final_paired.csv)，三套合计只作描述，见 [合并数](tables/pooled_descriptive.csv)、[合并流向](tables/pooled_flows.csv)。互动包含周车共同变化，不等价于只替换驾驶员。

{duration('final',cost[cost.label.str.startswith('T')])}
"""
    save('endpoint.md',text)
    print(statuses(ag,fl,['DS-DA']+filt))
if __name__=='__main__' and sys.argv[1]=='final': final()
