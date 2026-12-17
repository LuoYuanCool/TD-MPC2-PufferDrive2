"""Refresh C_v13 only, using committed C_v12/C_v13 fleet evaluations and clocks.

Run with ./cpu.sh results.py. No trainer, simulator, checkpoint or CPU replay.
"""
from collections import defaultdict
from pathlib import Path
from time import monotonic
import fcntl
import json
import os
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from C_v11.driving import COHORTS, SEED, DRAWS, BANDS, hist, draws_for, labels, point

assert DRAWS == 20000 and SEED == 20261119
STEPS = (0, 5000, *range(10000,300001,10000))
LAST = STEPS[-5:]
SEEDS = (1,2,3)
MODELS = ('13D','13B','12D','12B')
CONTRASTS = {
    '13D-12D': {'13D':1,'12D':-1},
    '13B-12B': {'13B':1,'12B':-1},
    '13D-13B': {'13D':1,'13B':-1},
    'interaction': {'13D':1,'13B':-1,'12D':-1,'12B':1},
}
CHINESE = {'13D-12D':'新 D−旧 D','13B-12B':'新 B−旧 B','13D-13B':'新 D−新 B',
           'interaction':'交互'}
ALL = ('all_agents','all')
LONG = ('all_agents','≥100')
SCOPES = [('all_agents',b) for b in BANDS] + [('target_all','all'),('target_outside','all')]
RATES = ['safe_success','incident','dnf','first_incident_collision','first_incident_offroad']
METRICS = [*RATES,'average_speed','events_per_km']
OUTCOMES = ('safe','incident','clean_timeout')
KEYS = ['scenario_id','track_id']
CLOCKS = ('agent_transitions','total_world_steps','train_seconds','wall_seconds',
          'eval_seconds','checkpoint_seconds','readout_updates','readout_seconds')
PATHS = {'13':HERE,'12':HERE.parent/'C_v12'}


def atomic(path, write):
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.partial')
    write(tmp)
    tmp.replace(path)


def save(name,table):
    atomic(HERE/name,lambda path:table.to_csv(path,index=False,float_format='%.12g'))


def scope(d,which):
    return hist.dist(hist.scoped(d,which[0]),which[1])


def root(key, seed):
    return PATHS[key[:2]]/(key[2]+str(seed))


def folder(key, seed, cohort, step):
    base = root(key,seed)
    return (base/'evaluations' if cohort=='fixed' else base.parent/cohort/base.name)/str(step)


def clock_rows(key,seed):
    paths = root(key,seed)/'logs'
    file = paths/'milestones.jsonl'
    clocks = {}
    if file.is_file():
        for line in file.read_text().splitlines():
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue  # unfinished append from the training process
            clocks[int(record['gradient_updates'])] = {
                **{k:record.get(k) for k in CLOCKS},
                'first_life_transitions':record.get('replay_committed_transitions')}
    done = paths/'complete.json'
    if done.is_file() and 300000 in clocks:
        record = json.loads(done.read_text())
        for k in ('wall_seconds','eval_seconds','train_seconds','training_agent_transitions'):
            clocks[300000]['final_'+k] = record.get(k)
    return clocks


def read_node(cohort,key,seed,step):
    path = folder(key,seed,cohort,step)
    meta = json.loads((path/'default_actor.json').read_text())
    model = key[2]+str(seed)
    expected = ('C_v'+key[:2],model,step,cohort,SEED,'default','default_actor',seed)
    if tuple(meta[field] for field in ('experiment','group','step','cohort','evaluation_seed',
           'condition_mode','mode','training_seed'))!=expected or meta.get('checkpoint_updates',step)!=step:
        raise ValueError(f'Unexpected official evaluation identity at {path}')
    file = path/'default_actor_all_vehicles.csv'
    d = pd.read_csv(file,dtype={'scenario_id':str},float_precision='round_trip')
    d = d.set_index(KEYS,verify_integrity=True).sort_index()
    d['incident'] = d.collision|d.offroad
    d['events'] = d.collision_events+d.offroad_events
    if not (len(d)==COHORTS[cohort] and d.index.get_level_values(0).nunique()==256
        and d.is_target.groupby(level=0).sum().eq(1).all() and d.safe_success.eq(d.success&~d.incident).all()
        and d.timeout.eq(~d.success).all() and d.dnf.eq(d.timeout&~d.incident).all()
        and d.first_incident_collision.add(d.first_incident_offroad).eq(d.incident.astype(int)).all()
        and d.safe_success.sum()==meta['all_agents']['n_safe_success']
        and np.isfinite(d[[*RATES,'average_speed','distance_m','start_goal_distance','events']].to_numpy(float)).all()):
        raise ValueError(f'Incomplete first-life evaluation at {path}')
    if cohort=='fixed' and ((d.start_goal_distance>=100).sum(),(d.is_target&~d.starts_inside_goal_radius).sum())!=(272,224):
        raise ValueError(f'Wrong fixed population at {path}')
    d.attrs['shared_from'] = str(meta.get('shared_from') or '')
    return d


def identity(a,b):
    hist.paired_inputs(a,b,background=True)
    k = ['v0','w_progress','w_comfort','w_risk']
    np.testing.assert_allclose(a[k],b[k],rtol=0.,atol=1e-5)


def stamp(*files):
    return 'x'.join(str(f.stat().st_mtime_ns) for f in files)


def learning_curve():
    # The JSON is committed last. A subsequent replacement invalidates the cached
    # point estimates. Refresh the clocks separately, including late completion.
    csv = HERE/'learning_curve.csv'
    old = defaultdict(list)
    if csv.is_file() and csv.stat().st_mtime_ns>=Path(__file__).stat().st_mtime_ns:
        table = pd.read_csv(csv,keep_default_na=False)
        for row in table.to_dict('records'):
            old[row['cohort'],row['arm'],row['seed'],row['step']].append(row)
    seen,refs,rows = {},{},[]
    for arm in MODELS:
        for seed in SEEDS:
            model = arm[2]+str(seed)
            clocks = clock_rows(arm,seed)
            for cohort in COHORTS:
                for t in STEPS if cohort=='fixed' else (300000,):
                    path = folder(arm,seed,cohort,t)
                    marker = path/'default_actor.json'
                    data = path/'default_actor_all_vehicles.csv'
                    if not marker.is_file() or not data.is_file() or not (path/'default_actor_targets.csv').is_file():
                        continue
                    k = (cohort,arm,seed,t)
                    sig = stamp(marker,data)
                    axis = clocks.get(t,{})
                    if old[k] and old[k][0]['stamp']==sig:
                        rows.extend({**v,**axis} for v in old[k])
                    else:
                        d = read_node(*k)
                        if cohort in refs:
                            identity(refs[cohort],d)
                        else:
                            refs[cohort] = d
                        long = scope(d,LONG)
                        base = dict(experiment='C_v'+arm[:2],arm=arm,model=model,method=arm[2],seed=seed,
                            cohort=cohort,step=t,shared_from=d.attrs['shared_from'],stamp=sig,
                            n_long=len(long),n_long_safe=int(long.safe_success.sum()),
                            long_safe_rate=long.safe_success.mean(),**axis)
                        for which in SCOPES:
                            x = scope(d,which)
                            if not len(x):
                                continue
                            metrics = point(x)
                            for field in RATES[3:]:
                                metrics[field] = int(x[field].sum())
                                metrics[field+'_rate'] = x[field].mean()
                            rows.append(dict(**base,scope=which[0],band=which[1],**metrics))
                    seen[k] = sig
    if rows:
        frame = pd.DataFrame(rows)
        save('learning_curve.csv',frame)
        return frame,seen
    return pd.DataFrame(),seen


def distributions(d,scene,draws,which):
    """For each resample recompute rates and the event / mileage ratio separately."""
    x = scope(d,which)
    values = x[[*RATES,'average_speed','events','distance_m']].to_numpy(float)
    totals = np.zeros((len(scene),values.shape[1]+1))
    positions = scene.get_indexer(x.index.get_level_values(0))
    assert (positions>=0).all()
    np.add.at(totals[:,:-1],positions,values)
    np.add.at(totals[:,-1],positions,1.)
    s = draws @ totals
    with np.errstate(divide='ignore',invalid='ignore'):
        means = s[:,:6]/s[:,8:9]
        means[:,:5] *= 100.
        km = 1000.*s[:,6]/s[:,7]
    return np.column_stack((means,km))


def summary(sample,per_seed=None):
    result = {}
    for j,k in enumerate(METRICS):
        valid = sample[1:,j]
        valid = valid[np.isfinite(valid)]
        result[k+'_delta'] = sample[0,j]
        result[k+'_draws'] = len(valid)
        if len(valid):
            result[k+'_low'],result[k+'_high'] = np.quantile(valid,[.025,.975])
        if per_seed is not None:
            vals = np.array([v[0,j] for v in per_seed])
            result[k+'_sd'] = vals.std(ddof=1)
            result[k+'_positive'] = int((vals>1e-10).sum())
            result[k+'_negative'] = int((vals< -1e-10).sum())
            result[k+'_zero'] = int((np.abs(vals)<=1e-10).sum())
            result.update({f'{k}_s{i}':v for i,v in enumerate(vals,1)})
    return result


def flow(left,right):
    # Matrix runs from the right-hand comparator to the left-hand candidate.
    a = right.incident.astype(int)+right.dnf.astype(int)*2
    b = left.incident.astype(int)+left.dnf.astype(int)*2
    m = np.bincount(3*a.to_numpy()+b.to_numpy(),minlength=9).reshape(3,3)
    rescue,lost = m[1:,0].sum(),m[0,1:].sum()
    net = rescue-lost
    assert net==left.safe_success.sum()-right.safe_success.sum()
    assert net==right.incident.sum()-left.incident.sum()+right.dnf.sum()-left.dnf.sum()
    return dict(rescue=rescue,lost=lost,net=net,
        **{f'{x}_to_{y}':m[i,j] for i,x in enumerate(OUTCOMES) for j,y in enumerate(OUTCOMES)})


def changes(left,right,c,step,seed,comp):
    change = left.safe_success!=right.safe_success
    a,b = labels(right[change]),labels(left[change])
    out = left[change][['map_id','start_goal_distance','is_target','starts_inside_goal_radius']].reset_index()
    out['cohort'],out['step'],out['seed'],out['comparison'] = c,step,seed,comp
    out['initial'],out['final'] = a,b
    out['change'] = np.where(b=='safe','rescue','lost')
    return out


def plans(seen,cohort):
    # Latest is specific to a seed and contrast. Do not average unlike clocks.
    for kind in (('latest','endpoint','mean5') if cohort=='fixed' else ('endpoint',)):
        for name,terms in CONTRASTS.items():
            available = {}
            for s in SEEDS:
                times = [t for t in STEPS if all((cohort,key,s,t) in seen for key in terms)]
                if kind=='latest':
                    steps = (max(times),) if times else ()
                elif kind=='endpoint':
                    steps = (300000,) if 300000 in times else ()
                else:
                    steps = tuple(LAST) if set(LAST)<=set(times) else ()
                available[s] = steps
            yield kind,name,available

def paired(seen):
    cached = {}
    file = HERE/'paired.csv'
    changed_file = HERE/'vehicle_changes.csv'
    if file.is_file() and changed_file.is_file() and file.stat().st_mtime_ns>=Path(__file__).stat().st_mtime_ns:
        old = pd.read_csv(file)
        old_changes = pd.read_csv(changed_file,dtype={'scenario_id':str})
        for keys,part in old.groupby(['cohort','kind','comparison']):
            cached[keys] = part
    records,changed = [],[]
    for cohort in COHORTS:
        jobs = []
        for kind,comp,available in plans(seen,cohort):
            terms = CONTRASTS[comp]
            sig = '|'.join(f'{seed}-{g}-{t}={seen[cohort,g,seed,t]}'
                for seed,ts in available.items() for t in ts for g in terms) or 'pending'
            prev = cached.get((cohort,kind,comp))
            if prev is not None and prev.stamp.eq(sig).all():
                records.extend(prev.to_dict('records'))
                if kind!='mean5' and comp!='interaction':
                    changed.append(old_changes.loc[(old_changes.cohort==cohort)&
                        (old_changes.kind==kind)&(old_changes.comparison==comp)])
                continue
            jobs.append((kind,comp,available,sig))
        data = {}
        for kind,comp,available,sig in jobs:
            for s,ts in available.items():
                for key in CONTRASTS[comp]:
                    for t in ts:
                        if (key,s,t) not in data:
                            x = read_node(cohort,key,s,t)
                            if data:
                                identity(next(iter(data.values())),x)
                            data[key,s,t] = x
        if data:
            ref = next(iter(data.values()))
            scene,draw = draws_for(ref)
        for which in SCOPES:
            # Cache draws only for this cohort and stratum. Reusing a draw row for
            # every comparison, seed and time retains all within-scene correlations.
            values = {}
            for kind,comp,available,sig in jobs:
                if which not in (ALL,LONG) and kind!='endpoint':
                    continue
                terms = CONTRASTS[comp]
                basic = dict(cohort=cohort,kind=kind,comparison=comp,scope=which[0],band=which[1],stamp=sig)
                arr = []
                for s,ts in available.items():
                    if not ts:
                        records.append(dict(**basic,seed=s,step=300000 if kind!='latest' else None,available=False))
                        continue
                    diff = 0.
                    for key,coef in terms.items():
                        for t in ts:
                            index = (key,s,t)
                            if index not in values:
                                values[index] = distributions(data[index],scene,draw,which)
                            diff += (coef/len(ts))*values[index]
                    n = len(scope(ref,which))
                    transition = {}
                    if len(terms)==2 and len(ts)==1:
                        left,right = [data[key,s,ts[0]] for key in terms]
                        transition = flow(scope(left,which),scope(right,which))
                        if which==ALL and not (kind=='latest' and ts[0]==300000):
                            detail = changes(left,right,cohort,ts[0],s,comp)
                            detail['kind'] = kind
                            changed.append(detail)
                    assert abs(sum(diff[0,:3]))<1e-7
                    records.append(dict(**basic,seed=s,step=ts[-1],available=True,n=n,
                                        **transition,**summary(diff)))
                    arr.append(diff)
                ready = len(arr)==len(SEEDS) and len(set(available.values()))==1
                step = available[1][-1] if ready else (300000 if kind!='latest' else None)
                extra = summary(sum(arr)/len(arr),arr) if ready else {}
                records.append(dict(**basic,seed=0,step=step,n=len(scope(ref,which)) if ready else None,
                                    available=ready,**extra))
        if data:
            del scene,draw,ref,data,values
    table = pd.DataFrame(records)
    # Stable schema even before the first comparable pair.
    fields = ['rescue','lost','net',*[f'{k}_{s}' for k in METRICS
              for s in ('delta','low','high','draws','sd','positive','negative','zero','s1','s2','s3')]]
    table = table.reindex(columns=[*table.columns,*[k for k in fields if k not in table]])
    detail = pd.concat(changed,ignore_index=True) if changed else pd.DataFrame(columns=[
        *KEYS,'map_id','start_goal_distance','is_target','starts_inside_goal_radius','cohort',
        'step','seed','comparison','initial','final','change','kind'])
    save('vehicle_changes.csv',detail)
    save('paired.csv',table)
    return table


def by_scope(table,which=ALL,cohort='fixed'):
    return table[(table.scope==which[0])&(table.band==which[1])&(table.cohort==cohort)]


def stability(curve):
    # Equal weight for each of the five planned assessments. Never use the
    # latest five available checkpoints in place of 260–300K.
    rows = []
    for which in [ALL,LONG]:
        q = by_scope(curve,which)
        for (key,seed),d in q.groupby(['arm','seed']):
            x = d[d.step.isin(LAST)]
            row = dict(arm=key,seed=seed,scope=which[0],band=which[1],nodes=len(x),available=len(x)==5)
            if len(x)==5:
                for name in METRICS:
                    v = x[name+'_rate' if name in RATES else name].to_numpy(dtype=float)
                    row[name+'_mean'] = v.mean()
                    row[name+'_sd'] = v.std(ddof=1)
            rows.append(row)
    result = pd.DataFrame(rows)
    save('last_five.csv',result)
    return result


def prefixes(curve):
    """Check each vehicle: identical totals can mask offsetting outcome changes."""
    q = by_scope(curve)
    result = []
    previous = {}
    path = HERE/'prefix.csv'
    if path.is_file() and path.stat().st_mtime_ns>=Path(__file__).stat().st_mtime_ns:
        for r in pd.read_csv(path).to_dict('records'):
            previous[r['experiment'],r['seed'],r['step']] = r
    for v in ('12','13'):
        for seed in SEEDS:
            early = q[(q.seed==seed)&(q.step<=100000)]
            b = early[early.arm==v+'B'].set_index('step')
            d = early[early.arm==v+'D'].set_index('step')
            for t in sorted(d.index.intersection(b.index)):
                signature = f"{d.loc[t,'stamp']}|{b.loc[t,'stamp']}"
                cache = previous.get(('C_v'+v,seed,t))
                if cache is not None and cache.get('stamp')==signature:
                    result.append(cache)
                    continue
                left,right = (read_node('fixed',v+g,seed,t) for g in 'DB')
                identity(left,right)
                changed = int((labels(left)!=labels(right)).sum())
                result.append(dict(experiment='C_v'+v,seed=seed,step=t,stamp=signature,
                    vehicles=len(left),changed=changed,
                    **{k+'_delta':100.*(left[k].sum()-right[k].sum())/len(left) for k in RATES}))
    frame = pd.DataFrame(result,columns=['experiment','seed','step','stamp','vehicles','changed',
                                        *[k+'_delta' for k in RATES]])
    save('prefix.csv',frame)
    return frame


def plot(curve):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.font_manager import FontProperties
    font = Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    if font.exists():
        plt.rcParams.update({'font.family':FontProperties(fname=font).get_name(),'axes.unicode_minus':False})
    q = by_scope(curve)
    colors = {'D':'#2859b1','B':'#067c62'}
    fig,axes = plt.subplots(3,3,figsize=(12.5,8.1),sharex=True,sharey='row',layout='constrained')
    for seed in SEEDS:
        for i,(field,title) in enumerate([('safe_success_rate','无事故到达'),('incident_rate','事故'),
                                           ('dnf_rate','无事故超时')]):
            ax = axes[i,seed-1]
            for arm in MODELS:
                d = q[(q.arm==arm)&(q.seed==seed)].sort_values('step')
                if d.empty:
                    continue
                old = arm.startswith('12')
                y = d.set_index('step')[field].reindex(STEPS).astype(float)
                ax.plot(np.array(STEPS)/1000,100*y,ls='--' if old else '-',color=colors[arm[-1]],
                    alpha=.58 if old else 1.,lw=1.35 if old else 1.8,marker='.',ms=3)
            ax.axvline(100,color='.6',lw=.8,ls=':')
            ax.set(xlim=(-4,304),xticks=range(0,301,50))
            ax.spines[['right','top']].set_visible(False)
            ax.grid(axis='y',color='.88',lw=.6)
            if seed==1:
                ax.set_ylabel(title+'（%）')
            if i==0:
                ax.set_title(f'Seed {seed}')
            if i==2:
                ax.set_xlabel('正式更新（千次）')
    fig.suptitle('固定集全车首生结局   蓝色 D，绿色 B   实线 C_v13，虚线 C_v12   竖线为 100K')
    atomic(HERE/'figures'/'driving.png',lambda p:fig.savefig(p,format='png',dpi=155))
    plt.close(fig)


def show(x,decimals=2):
    return 'NA' if pd.isna(x) or x=='' else f'{float(x):,.{decimals}f}'


def ci(row,k):
    if not row.available or pd.isna(row[k+'_delta']):
        return 'NA'
    return f"{row[k+'_delta']:+.2f} [{row[k+'_low']:+.2f}, {row[k+'_high']:+.2f}]"


def interpret(table,prefix):
    avg = table[(table.seed==0)&(table.kind=='endpoint')&table.available].set_index('comparison')
    if len(avg)!=4:
        return ('固定集 300K 还没有三组完整的同种子配对。下列阶段数据只比较各对照的最新共同更新号。'
                '部分种子的结果不能判断改动是否稳定，也不能用途中较好的节点替代 300K。')
    d,b,within,inter = (avg.loc[k] for k in CONTRASTS)
    def values(row):
        return '、'.join(ci(row,k) for k in ['safe_success','incident','dnf'])
    text = [f'三种子等权平均，无事故到达、事故、无事故超时的差及场景区间依次为新 D−旧 D {values(d)}，'
            f'新 B−旧 B {values(b)}，新 D−新 B {values(within)}，交互 {values(inter)} 个百分点。']
    for key,r in [('D',d),('B',b),('新 D 相对新 B',within)]:
        if r.incident_delta<0 and r.dnf_delta>0:
            text.append(f'{key} 的事故率下降伴随无事故超时增加，净到达变化 {r.safe_success_delta:+.2f} 个百分点。')
    if inter.incident_high<0 and inter.safe_success_low>0 and inter.dnf_high<=0:
        text.append('相较原 B/D 差异，新 D 相对新 B 在事故、安全到达和无事故超时三项均得到有利的场景区间，'
                    '与安全跨步路径带来额外增益的假设相符。')
    elif d.safe_success_delta>0 and b.safe_success_delta>0 and all(
            inter[k+'_low']<=0<=inter[k+'_high'] for k in RATES[:3]):
        text.append('B 与 D 的无事故到达率均有正向点估计。优先考虑一般策略优化改善，'
                    '交互区间均含零，但无法据此认定两种方法改善相等。')
    else:
        text.append('上述联合比较不足以证明安全跨步反传的安全与通行权衡得到改善。')
    heterogeneous = [CHINESE[k] for k,r in avg.iterrows() if any(
        r[f+'_positive'] and r[f+'_negative'] for f in RATES[:3])]
    if heterogeneous:
        text.append('、'.join(heterogeneous)+' 至少有一项结局在不同种子中出现相反方向，'
                    '不能把平均差解释为稳定的训练效果。')
    if prefix.changed.gt(0).any():
        text.append('显式风险乘子启用前，B、D 已有车辆结局不同，最终差异也可能包含早期轨迹分化。')
    text.append('这些数值只衡量闭环结局。仅凭这些结果不能判断动作饱和、梯度强弱或方向。')
    return ' '.join(text)

def report(curve,table,last,prefix):
    fixed = by_scope(curve)
    current = fixed[fixed.experiment=='C_v13']
    p = by_scope(table)
    endpoint = p[p.kind=='endpoint']
    done = int((current.step==300000).sum())
    lines = ['# C_v13 驾驶结果','',
        f'固定集已收到新实验的 {len(current)}/{len(STEPS)*6} 组次评估记录，其中 {done}/6 组到达 300K。'
        '主要终点为固定集 300K 全车无事故到达率。仅使用正式闭环归档，旧版数据作为同种子对照，保留 C_v12 原预注册结论。','',
        interpret(p,prefix),'','## 各组当前进度','',
        '每行是该组最新固定集节点。更新数不同的行不可直接比较。交互量、首生提交与墙钟取权重可用时的累计值，'
        '含热身和此前已发生的评估，停机单列于原始日志。','',
        '| 新组 | 节点 | 无事故到达 | 事故 | 无事故超时 | 长途到达 | 全车交互 | 首生提交 | 墙钟秒 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    def safe(r):
        return f'{r.n_safe_success}/{r.n}（{r.safe_success_rate:.2%}）'
    for group in ('D1','B1','B2','D2','D3','B3'):
        d = current[current.model==group]
        if d.empty:
            lines.append(f'| {group} | NA | NA | NA | NA | NA | NA | NA | NA |')
        else:
            r = d.sort_values('step').iloc[-1]
            lines.append(f'| {group} | {r.step//1000}K | {safe(r)} | {r.n_incident} | {r.n_dnf} | '
                f'{r.n_long_safe}/{r.n_long} | {show(r.get("agent_transitions"),0)} | '
                f'{show(r.get("first_life_transitions"),0)} | {show(r.get("wall_seconds"),1)} |')
    reuse = current[(current.step==0)&current.shared_from.fillna('').ne('')]
    lines += ['','0K 在同种子起点核对一致后可复用一次评估，复用行保留来源，不能算作独立证据。'
        +('已标注 '+ '、'.join(f'{r.model} 取自 {r.shared_from}' for r in reuse.itertuples())+'。' if len(reuse) else '当前没有复用记录。'),
        '','![两版 B 和 D 的固定集首生曲线](figures/driving.png)','',
        '## 同种子配对','',
        '各对比按左侧减右侧。交互为（新 D−新 B）−（旧 D−旧 B）。无事故到达、事故、无事故超时三类互斥。'
        '事故指发生过碰撞或出界，事故与到达同帧归事故。救回指从右侧失败到左侧无事故到达，转失相反。'
        '净增等于救回减转失，也等于事故减少数加无事故超时减少数。交互与多节点均值不定义逐车救回。','',
        '差值以百分点计，方括号为 95% 场景区间。NA 表示尚无该配对或不适用。各行以同一场景集内的 scenario_id、track_id 按首生配对。'
        '阶段只取各方共同完成的最新节点，300K 只在终点表展示。','']
    def pair_rows(rows):
        header = ['| 对比 | Seed | 节点 | 救回 / 转失 / 净增 | 无事故到达差 | 事故差 | 无事故超时差 |',
                  '|---|---:|---:|---:|---:|---:|---:|']
        for _,r in rows.iterrows():
            flow_text = 'NA' if pd.isna(r.rescue) else f'{int(r.rescue)} / {int(r.lost)} / {int(r.net):+d}'
            step = 'NA' if pd.isna(r.step) else f'{int(r.step)//1000}K'
            header.append(f'| {CHINESE[r.comparison]} | {r.seed} | {step} | {flow_text} | '
                      +' | '.join(ci(r,k) for k in RATES[:3])+' |')
        return header
    partial = p[(p.kind=='latest')&(p.seed!=0)&p.available&(p.step<300000)]
    if len(partial):
        lines += ['### 最新共同阶段','',*pair_rows(partial),'']
    lines += ['### 固定集 300K','',*pair_rows(endpoint[endpoint.seed!=0]),'',
        '每组训练种子先单独求差。仅同一时点三种子全部到齐后计算等权均值、样本标准差及方向个数。'
        '20,000 次场景配对重采样使用原评估种子 20261119，每次从整套名单有放回抽 256 个场景，保留其中全部车辆。'
        '同一抽样用于各版本、种子和时点。每次按抽中车数重算比例，再做对比和三种子等权平均。'
        '区间是场景重采样的 2.5% 与 97.5% 分位数，不能替代训练种子的不确定性。','',
        '| 对比 | 量 | 三种子差值 | 均值及场景区间 | 样本标准差 | 正 / 零 / 负 |',
        '|---|---|---:|---:|---:|---:|']
    for _,r in endpoint[endpoint.seed==0].iterrows():
        for k,label in zip(RATES,['安全到达','事故','无事故超时']):
            a = ' / '.join(f"{r[k+'_s'+str(s)]:+.2f}" for s in SEEDS) if r.available else 'NA'
            sign = ' / '.join(str(int(r[k+'_'+u])) for u in ('positive','zero','negative')) if r.available else 'NA'
            lines.append(f'| {CHINESE[r.comparison]} | {label} | {a} | {ci(r,k)} | {show(r[k+"_sd"])} | {sign} |')
    lines += ['','## 终点与末五节点','',
        '长途指首生初距至少 100 米的车。首碰撞和首出界按首次事故类型分开。事件率按所有碰撞与出界事件总数除以全车总公里数。'
        '均速按车等权。末五点要求 260K、270K、280K、290K 和 300K 都完成，五次结果等权，均值只作辅助。','',
        '| 版本与组 | 无事故到达 | 事故 | 无事故超时 | 首碰撞 / 首出界 | 事件/km | 长途安全到达 | 均速 m/s | 末五点安全到达 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in fixed[fixed.step==300000].itertuples():
        z = last[(last.band=='all')&(last.arm==r.arm)&(last.seed==r.seed)&last.available]
        avg = 'NA' if z.empty else f'{z.safe_success_mean.iat[0]:.2%}'
        lines.append(f'| {r.experiment} {r.model} | {safe(r)} | {r.n_incident}（{r.incident_rate:.2%}） | '
            f'{r.n_dnf}（{r.dnf_rate:.2%}） | {r.first_incident_collision} / {r.first_incident_offroad} | '
            f'{r.events_per_km:.2f} | {r.n_long_safe}/{r.n_long} | {r.average_speed:.2f} | {avg} |')
    lines += ['','### 末五点、长途与历史名单复评','',
        '复评仅使用同一历史场景集内的 300K 归档，不能与固定集合并扩大样本。下表为完整的三种子均值。'
        '每个种子的分项留在配对表。','',
        '| 样本 | 对比 | 无事故到达差 | 事故差 | 无事故超时差 |',
        '|---|---|---:|---:|---:|']
    for cohort,which,kind,desc in [('fixed',ALL,'mean5','固定集末五点'),('fixed',LONG,'endpoint','固定集长途'),
            ('independent',ALL,'endpoint','复评一'),('fresh',ALL,'endpoint','复评二')]:
        base = by_scope(table,which,cohort)
        for _,r in base[(base.kind==kind)&(base.seed==0)].iterrows():
            lines.append(f'| {desc} | {CHINESE[r.comparison]} | '+' | '.join(ci(r,k) for k in RATES[:3])+' |')
    lines += ['','## 起点与归因限制','',
        '100K 前显式风险乘子为零。按同一版本、同一训练种子逐车核对 B 与 D 的三类结局，'
        '下表给出首个已有车辆结局不同的共同节点和 100K 的 D−B 差值。结局相同也不能证明训练参数和采样轨迹完全相同。'
        '若前缀已经分化，后期差异无法全部归给安全跨步反传。','',
        '| 版本 | Seed | 可比节点 | 首次结局不同 | 100K 不同车辆 | 100K 安全到达差 | 100K 事故差 | 100K 无事故超时差 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for (experiment,seed),h in prefix.groupby(['experiment','seed']):
        changed = h[h.changed>0]
        first = f'{changed.step.min()//1000}K' if len(changed) else '未见'
        at = h[h.step==100000]
        count = 'NA' if at.empty else f'{at.changed.iat[0]}/{at.vehicles.iat[0]}'
        v = ['NA']*3 if at.empty else [f'{at.iloc[0][k+"_delta"]:+.2f}' for k in RATES[:3]]
        lines.append(f'| {experiment} | {seed} | {len(h)} | {first} | {count} | '+' | '.join(v)+' |')
    lines += ['','[全部正式节点及分层](learning_curve.csv) · [逐种子及汇总配对](paired.csv) · '
        '[逐车救回与转失](vehicle_changes.csv) · [末五点](last_five.csv) · [前缀差异](prefix.csv)','',
        '原始点表的比例为 0 至 1，配对表中比例差为百分点。scope 另列指定车与圈外指定车，band 含六档初距。'
        'paired.csv 的 seed=0 代表同节点三种子汇总。复跑命令为 `./cpu.sh results.py`。']
    atomic(HERE/'DRIVING.md',lambda path:path.write_text('\n'.join(lines)+'\n'))


def main():
    start = monotonic()
    with (HERE/'reports'/'results.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        curve,seen = learning_curve()
        if curve.empty:
            print('No completed official fleet evaluations yet.',flush=True)
            return
        table = paired(seen)
        last = stability(curve)
        early = prefixes(curve)
        plot(curve)
        report(curve,table,last,early)
        print(f'C_v13 driving statistics: {len(seen)} official nodes including C_v12, '
              f'{monotonic()-start:.2f}s',flush=True)


if __name__=='__main__':
    main()
