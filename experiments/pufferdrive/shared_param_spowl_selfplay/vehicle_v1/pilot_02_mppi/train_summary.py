"""Aggregate exact per-batch and per-first-life collection provenance for T0 and T1."""
from pathlib import Path
import csv
import io
import json
import os
import numpy as np

ROOT=Path(__file__).resolve().parent
REPORTS=ROOT/'train_reports'
POOLS=('global','recent')
FIELDS=('new','clean','selected','called','valid','changed','nonzero')


def replace(path, text):
    tmp=path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    tmp.write_text(text)
    tmp.replace(path)


def ratio(n,d):
    return n/d if d else None


def dist(x):
    if not x:
        return dict(n=0)
    return dict(n=len(x),mean=float(np.mean(x)),**{f'p{q}':float(np.percentile(x,q)) for q in (0,5,25,50,75,95,99,100)})


def read(logs,key):
    with (logs/f'{key}.jsonl').open() as f:
        return [json.loads(line) for line in f if line.strip()]


def actions(rows,k):
    count=sum(r[k]['n'] for r in rows)
    if not count:
        return dict(n=0)
    total=lambda v: np.sum([r[k][v] for r in rows],0)/count
    mu=total('sum')
    return dict(n=count,mean=mu.tolist(),std=np.sqrt(np.maximum(0,total('square')-mu**2)).tolist(),
                saturation=total('sat').tolist())


def exposure(rows, n):
    stats={f:sum(r[f] for r in rows) for f in FIELDS}
    stats['old']=n-stats['new']
    return dict(n=n,counts=stats,shares={k:ratio(v,n) for k,v in stats.items()})


def pool_summary(records,key):
    # 16 updates × (128 global + 128 recent) with 3 outgoing actions each.
    n=len(records)*16*128
    each=[r[key] for r in records]
    hist=np.asarray([r['hist'] for r in each],np.int64).reshape(-1,4)
    assert (hist.sum(1)==128).all()
    totals=[{f:sum(r[f]) for f in FIELDS} for r in each]
    out=exposure(totals, n*3)
    assert out['counts']['changed']==int((hist @ np.arange(4)).sum())
    for f in ('called','changed','new'):
        out['batch_'+f]=dist([v/(128*3) for r in each for v in r[f]])
    out.update(windows=n, replaced_steps=hist.sum(0).tolist(),
               replaced_shares=(hist.sum(0)/n).tolist(),any_replaced=float(1-hist[:,0].sum()/n))
    return out


def direct_details(records):
    summary={}
    for mode,rows in [('all',records)]+[(k,[r for r in records if r['selected']==v])
                                         for k,v in (('selected',True),('ordinary',False))]:
        incident=sum(r['incident'] for r in rows)
        lam=[r['lambda_eff'] for r in rows]
        changed=[r for r in rows if r['safety']['changed']]
        called=[r for r in rows if r['safety']['called']]
        d=dict(vehicles=len(rows),incidents=incident, rate=ratio(incident,len(rows)),
               ever_called=len(called),ever_changed=len(changed),
               effective_multiplier=dist(lam),delta_multiplier=dist([r['lambda_eff']-r['previous_lambda'] for r in rows]),
               g0=dist([r['cost'] for r in rows]))
        for k in ('task','safety'):
            items=[r[k] for r in rows]
            d[k]=exposure(items,sum(r['n'] for r in items))
        assert d['task']['counts']['called']==d['safety']['counts']['called']
        summary[mode]=d
    return summary


def segment(c,s,v):
    plans=[x['calls'] for x in c if x['calls'] is not None]
    resets=[x for r in c for x in r['resets']]
    chosen=sum(x['selected'] for x in resets)
    primary=exposure([r['primary'] for r in c],sum(r['primary']['n'] for r in c))
    delta=[d for x in plans for d in x['delta']]
    assert sum(d>1e-5 for d in delta)==primary['counts']['changed']
    assert len(delta)==primary['counts']['called']
    actual=sum(x['all']['n'] for x in c)
    pools={k:pool_summary(s,k) for k in POOLS}
    denomin=sum(p['n'] for p in pools.values())
    both={f:sum(p['counts'][f] for p in pools.values())/denomin for f in ('called','changed','old','new')}
    return dict(updates=len(c)*16,scenes=len(resets),assigned=chosen,assigned_fraction=ratio(chosen,len(resets)),
                eligible=sum(x['eligible'] for x in c),all_frames=actual,first=primary,actual_calls=len(delta),
                accepted=sum(sum(x['accept']) for x in plans),changed_rate_per_call=ratio(primary['counts']['changed'],len(delta)),
                nonzero_rate_per_call=ratio(primary['counts']['nonzero'],len(delta)),delta=dist(delta),
                nonzero_delta=dist([x for x in delta if x>0]),vector_batches=len(plans),
                planner_computed_rows=sum(x['timing']['computed_rows'] for x in plans),
                model_ms=dist([x['timing']['model_ms'] for x in plans]),
                wall_ms=dist([x['timing']['wall_ms'] for x in plans]),
                actions={k:actions(c,k) for k in ('actor','all','first','assigned_actor','assigned_executed')},
                multiplier_per_update=dist([x['lambda_eff'] for x in c]),
                multiplier_active=sum(x['lambda_eff']>0 for x in c)/len(c),
                supervision=direct_details(v),pools=pools,both_pools=both)


def analyze(route):
    root=ROOT/route
    logs=root/'logs'
    complete=json.loads((logs/'complete.json').read_text())
    end=complete['gradient_updates']
    c=read(logs,'collection')
    s=read(logs,'samples')
    v=read(logs,'committed')
    checkpoints=[dict(step=300000,resume=str(ROOT.parent/'pilot_01/D/checkpoints/resume-00300000.pt'))]
    for k in range(310000,end+1,10000):
        ck=root/'checkpoints'
        files=dict(step=k,resume=str(ck/f'resume-{k:08d}.pt'),weights=str(ck/f'step-{k:08d}.pt'))
        assert all(Path(files[name]).is_file() for name in ('resume','weights'))
        checkpoints.append(files)
    assert [x['first_update'] for x in c]==[x['first_update'] for x in s]==list(range(300001,end+1,16))
    assert [x['uid'] for x in v]==list(range(v[0]['uid'],v[-1]['uid']+1))
    assert complete['new_agent_transitions']==sum(r['all']['n'] for r in c)
    assert complete['new_replay_transitions']==sum(r['safety']['n'] for r in v)
    assert complete['pid']['vehicles']-complete['initial_counts']['pid_readings']['vehicles']==len(v)
    totals=dict(total=segment(c,s,v))
    for up in range(310000,end+1,10000):
        totals[str(up)]=segment([r for r in c if up-10000<r['first_update']<=up],
                                 [r for r in s if up-10000<r['first_update']<=up],
                                 [r for r in v if up-10000<r['step']<=up])
    overall=totals['total']
    if route=='T1' and overall['assigned'] and not overall['first']['counts']['changed']:
        raise RuntimeError('T1 did not execute a changed action, inspect assignments and S returns')
    if route=='T0':
        assert overall['actual_calls']==overall['first']['counts']['changed']==0
    metrics={key:complete[key] for key in ('new_updates','new_world_steps','new_agent_transitions','new_replay_transitions',
        'wall_seconds','eval_seconds','checkpoint_seconds','planning_seconds','train_seconds','readout_seconds',
        'peak_gpu_bytes','downtime_seconds','pid','initial_counts')}
    metrics['updates_per_training_second']=metrics['new_updates']/metrics['train_seconds']
    metrics['agents_per_training_second']=metrics['new_agent_transitions']/metrics['train_seconds']
    return dict(metrics=metrics,checkpoints=checkpoints,period=totals,optimizer=read(logs,'optimizer'))


def pct(n):
    return '—' if n is None else f'{100*n:.4f}%'


def f(n):
    return '—' if n is None else f'{n:.6g}'


def main():
    REPORTS.mkdir(exist_ok=True)
    result={k:analyze(k) for k in ('T0','T1') if (ROOT/k/'logs/complete.json').is_file()}
    if not result:
        raise RuntimeError('No committed training results.')
    test=json.loads((REPORTS/'restore.json').read_text())
    assert test['pass']
    replace(REPORTS/'training.json',json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
    buf=io.StringIO()
    tab=csv.writer(buf)
    tab.writerow(['group','absolute_update','pool','windows','transitions','zero','one','two','three',
                  'any_replaced_fraction','old_fraction','called_fraction','valid_fraction','replaced_fraction'])
    for route in result:
        for row in read(ROOT/route/'logs','samples'):
            for key in POOLS:
                rec=row[key]
                for i,hist in enumerate(rec['hist']):
                    n=sum(hist)
                    tab.writerow([route,row['first_update']+i,key,n,3*n,*hist,1-hist[0]/n,
                                  1-rec['new'][i]/(n*3),*(rec[x][i]/(n*3) for x in ('called','valid','changed'))])
    replace(REPORTS/'per_update.csv',buf.getvalue())
    lines=['# 配对续训与实际采集曝光量（Seed 1）','',
        '两组均从 pilot_01/D 的 300K 完整断点恢复，延续原 100K 标定、D 收益与风险全反传、优化器、读出、PID、Replay 和训练随机流。T0 全程使用原随机 Actor。T1 先生成同样的随机动作，仅在新抽中回合覆盖动作前仍干净的首生车。重生与首事故后的动作仍来自 Actor。两组都使用相同分配规则，T0 的抽中只代表标记。','',
        f'独立副本短测中，关闭规划后的两组连续 {test["common"]["n_updates"]} 次更新逐值相同。运行 S 后弃用动作时，{test["shadow"]["calls"]} 个真实合格帧的随机动作、环境结果、入池、采样、读出、模型、PID 及原随机状态与禁用规划逐值相同。运行中途保存后，{test["active_restore"]["calls"]} 帧的实际规划动作、标记、采样和更新一致。首次比较沿用原 CUDA Graph 路径，搜索隔离与中途恢复在相同 Eager 更新路径比较，避免图预热阶段本身影响判断。短测不计正式更新。详见 [恢复测试](train_reports/restore.json) 与 [差异配置及哈希](train_configs/branches.json)。','',
        '## 增量开销','','|组|新增更新 / 场景步|车辆步|新增首生转移|训练秒|规划秒（含于训练）|评估秒|存档秒|进程墙钟秒|更新/s|车辆步/s|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name,r in result.items():
        m=r['metrics']
        lines.append(f"|{name}|{m['new_updates']} / {m['new_world_steps']}|{m['new_agent_transitions']}|{m['new_replay_transitions']}|"+
                     '|'.join(f"{m[k]:.2f}" for k in ('train_seconds','planning_seconds','eval_seconds','checkpoint_seconds','wall_seconds','updates_per_training_second','agents_per_training_second'))+'|')
    lines+=['','## 从分配到实际执行','','每次动作差值取归一化两维最大绝对差，大于 1e−5 只用于替换计数。新回合在整场自然重置后抽签。合格为已抽中、仍在首生且此前无事故的车帧数。','',
            '|组 / 终点|新回合|抽中|合格|调用|有效|接受|差异非零|实际替换|替换 / 调用|差值 P50 / P95 / Max|',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|']
    entries=[(f'{name} {t}',a) for name,r in result.items() for t,a in r['period'].items()]
    for name,a in entries:
        p=a['first']['counts']
        q=' / '.join(f(a['delta'].get(k)) for k in ('p50','p95','p100'))
        lines.append(f"|{name}|{a['scenes']}|{a['assigned']}|{a['eligible']}|{p['called']}|{p['valid']}|{a['accepted']}|{p['nonzero']}|{p['changed']}|{pct(a['changed_rate_per_call'])}|{q}|")
    lines+=['','非 total 行为截至节点的上一完整 10K 区间。','',
            '|组 / 终点|合格随机提案标准差|合格执行标准差|合格提案饱和|合格执行饱和|全车执行标准差|全车执行饱和|',
            '|---|---|---|---|---|---|---|']
    for name,a in entries:
        pair=lambda k,x:(' / '.join(f(v) if x=='std' else pct(v) for v in a['actions'][k][x]) if a['actions'][k]['n'] else '—')
        lines.append(f"|{name}|"+'|'.join(pair(k,x) for x,ks in [('std',['assigned_actor','assigned_executed']),('saturation',['assigned_actor','assigned_executed']),('std',['all']),('saturation',['all'])] for k in ks)+'|')
    lines+=['','每格依次为纵向 / 转向。饱和采用归一化绝对值大于 0.95。','',
            '## H3 实际训练样本','','各池每次更新实际抽样 128 窗口，按绝对行号 s+1、s+2、s+3 查动作旁表。同一窗口可能在两池出现，按实际次数计入。旧转移以动作采集时间不晚于父断点为准，包含在途首生于分叉前的部分。','',
            '|组 / 终点|池|窗口数|替换 0 步|1 步|2 步|3 步|至少一步|替换转移|规划调用转移|旧转移|',
            '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name,a in entries:
        for k,b in a['pools'].items():
            lines.append(f"|{name}|{k}|{b['windows']}|"+'|'.join(pct(x) for x in
                      [*b['replaced_shares'],b['any_replaced'],*[b['shares'][f] for f in ('changed','called','old')]])+'|')
    lines+=['','## 一次性监督与真实车队反馈','','任务只到首次事故动作，安全监督与 Replay 写入覆盖完整首生，包括短于三步的车辆。PID 由同一分支全车反馈共同驱动，按车辆完成时的乘子归类，不存在按回合独立的 PID。','',
            '|组 / 终点|回合标记|反馈车数|事故率|调用车数 / 改动作车数|任务帧|任务调用 / 替换|入池及安全帧|安全调用 / 替换|平均 λ|平均刷新增量|',
            '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name,a in entries:
        for k,b in a['supervision'].items():
            tag=lambda v:' / '.join(pct(b[v]['shares'][f]) for f in ('called','changed'))
            lines.append(f"|{name}|{k}|{b['vehicles']}|{pct(b['rate'])}|{b['ever_called']} / {b['ever_changed']}|{b['task']['n']}|{tag('task')}|{b['safety']['n']}|{tag('safety')}|"+
                       f"{f(b['effective_multiplier'].get('mean'))}|{f(b['delta_multiplier'].get('mean'))}|")
    lines+=['','## 规划耗时与车队安全乘子','',
            '|组 / 终点|调用批次|含填充决策行数|单批 GPU P50 / P95 ms|单批完整 P50 / P95 ms|按更新计均值 λ|λ 激活|',
            '|---|---:|---:|---:|---:|---:|---:|']
    for name,a in entries:
        timing=lambda k:' / '.join(f(a[k].get(v)) for v in ('p50','p95'))
        lines.append(f"|{name}|{a['vector_batches']}|{a['planner_computed_rows']}|{timing('model_ms')}|{timing('wall_ms')}|{f(a['multiplier_per_update']['mean'])}|{pct(a['multiplier_active'])}|")
    lines+=['','## 优化器状态' ,'','学习率固定，编码器 9e−5，主模型其余组与 Actor 3e−4，独立读出 1e−3。读出额外计入原先的 144 次初始化拟合。恢复时尚未进行本组更新，故该行梯度及相对更新量未定义。下表的裁剪率按该节点之前的 10K 窗口统计，首次仅取一步。读出没有梯度裁剪。','',
            '|组|更新数|主模型、Actor、读出梯度范数|主模型、Actor 裁剪率|编码器、Actor、读出单步相对更新量|',
            '|---|---:|---|---|---|']
    for name,r in result.items():
        for rec in r['optimizer']:
            if 'norm' not in rec:
                continue
            g=rec['norm']
            lines.append(f"|{name}|{rec['step']}|"+' / '.join(f(v['grad_norm']) for v in g.values())+'|'+
                          ' / '.join(pct(g[k]['clip_rate']) for k in ('model','actor'))+'|'+
                          ' / '.join(f(rec['groups'][k]['relative_update']) for k in ('model.0','actor.0','readout.0'))+'|')
    lines+=['','[全部参数组、分位数、调用耗时及存档索引](train_reports/training.json)。[各更新步的分层采样比例](train_reports/per_update.csv)。原始日志保留每批分层计数、每次调用提案与执行动作、各完整首生旁表和反馈。训练时额外搜索没有写入任何候选或蒸馏目标。两组差异包含探索与车队反馈改变。','']
    replace(ROOT/'train_report.md','\n'.join(lines))
    print('Saved train_report.md',list(result))

if __name__=='__main__':
    main()
