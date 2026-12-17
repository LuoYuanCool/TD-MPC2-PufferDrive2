"""Incremental first-life analysis. Read only completed evaluations, without model imports."""
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import json
import math
import sys
import numpy as np
import pandas as pd

HOME = Path(__file__).resolve().parent
OUT = HOME / 'vehicles'
ROOT = HOME.parents[1]
KEYS = ['scenario_id','track_id']
N = {'fixed':1802,'independent':1691,'fresh':1843}
RUNS = ('D1','R1','B1','A1','R2','B2','D2','B3','D3','R3')
OUTCOMES = np.array(['safe','incident','clean_timeout'])
DIST = ['<25','25-50','50-100','100-150','150-200','>=200']
TIMES = (0,5000,*range(10000,300001,10000))
LATE = range(260000,300001,10000)
ID = ['map_id','is_target','start_goal_distance','starts_inside_goal_radius']
FIELDS = KEYS+ID+('success safe_success timeout dnf collision offroad episode_length first_incident_tick '
                 'first_incident_collision first_incident_offroad min_goal_distance entered_3m '
                 'end_goal_distance long_stationary longest_stationary_s').split()


def write_csv(name, data):
    p = OUT / (name + '.csv')
    tmp = p.with_suffix('.partial')
    pd.DataFrame(data).to_csv(tmp,index=False,float_format='%.10g')
    tmp.replace(p)


def read_table(path, **kw):
    return pd.read_csv(path,dtype={'scenario_id':str},float_precision='round_trip',**kw).set_index(
        KEYS,verify_integrity=True).sort_index()


def check(ok, message):
    if not ok:
        raise ValueError(message)


def node(c,g,t,ref):
    path = (ROOT/g/'evaluations' if c=='fixed' else ROOT/c/g)/str(t)
    marker = path/'default_actor.json'
    if not marker.is_file():
        return
    meta = json.loads(marker.read_text())
    check((meta['experiment'],meta['group'],meta['training_seed'],meta['cohort'],meta['step'],
           meta['checkpoint_updates'],meta['mode'],meta['condition_mode']) ==
          ('C_v12',g,int(g[1]),c,t,t,'default_actor','default'),'wrong identity')
    check((path/'default_actor_targets.csv').is_file(),'missing targets')
    if g[0]!='R' and t in (5000,10000,50000,100000,200000,300000):
        check('readout' in meta and (path/'readout_frames.npz').is_file(),'incomplete readout')
    if g[0]=='R' and t in (5000,10000,50000):
        check('reference' in meta and (path/'reference.npz').is_file(),'incomplete reference')
    source = path/'default_actor_all_vehicles.csv'
    cache = OUT/'nodes'/f'{c}_{g}_{t}.csv.gz'
    reuse = cache.is_file() and cache.stat().st_mtime_ns >= max(
        source.stat().st_mtime_ns,marker.stat().st_mtime_ns)
    x = read_table(cache if reuse else source,usecols=FIELDS)
    check(len(x)==N[c] and x.index.get_level_values(0).nunique()==256 and
          x.is_target.sum()==256 and x.is_target.groupby(level=0).sum().eq(1).all() and
          not x.isna().any().any(),'incomplete population')
    if ref is not None:
        check(ref.equals(x[ID]),'vehicle key, map, initial distance or target mismatch')
    if c=='fixed':
        check((x.start_goal_distance>=100).sum()==272 and
              (x.is_target & ~x.starts_inside_goal_radius).sum()==224,'fixed denominator')
    inc = x.collision|x.offroad
    check((x.safe_success==(x.success&~inc)).all() and (x.timeout==~x.success).all() and
          (x.dnf==(x.timeout&~inc)).all() and x.safe_success.sum()==meta['all_agents']['n_safe_success']
          and inc.sum()==meta['all_agents']['n_incident'],'outcome mismatch')
    check(((x.first_incident_tick>=0)==inc).all() and
          (x.first_incident_tick<x.episode_length).all() and
          (inc.astype(int)==x.first_incident_collision+x.first_incident_offroad).all() and
          ((x.min_goal_distance<3)==x.entered_3m).all(),'timing mismatch')
    if not reuse:
        temp = cache.with_suffix('.tmp')
        x.to_csv(temp,compression={'method':'gzip','compresslevel':1})
        temp.replace(cache)
    x['outcome'] = np.where(inc,1,np.where(x.success,0,2))
    return x


def summarize(x, info, tab):
    n = len(x)
    o = x.outcome.to_numpy()
    fail = int((o!=0).sum())
    d = x.start_goal_distance.to_numpy()
    bins = np.searchsorted([25,50,100,150,200],d,side='right')
    tx = x[x.dnf]
    tick = x.first_incident_tick
    tab['nodes'].append(dict(**info,n=n,scenes=256,safe=n-fail,failed=fail,incident=(o==1).sum(),
        collision_only=(x.collision&~x.offroad).sum(),offroad_only=(x.offroad&~x.collision).sum(),
        both=(x.collision&x.offroad).sum(),clean_timeout=len(tx),first_step=(tick==0).sum(),
        first_collision=x.first_incident_collision.sum(),first_offroad=x.first_incident_offroad.sum(),
        first_step_collision=((tick==0)&x.first_incident_collision.eq(1)).sum(),
        first_step_offroad=((tick==0)&x.first_incident_offroad.eq(1)).sum(),
        never_3m=(~tx.entered_3m).sum(),ever_3m=tx.entered_3m.sum(),stationary=tx.long_stationary.sum(),
        end_median=tx.end_goal_distance.median(),end_mean=tx.end_goal_distance.mean()))
    scopes = dict(all=np.ones(n,bool),long=d>=100,target=x.is_target,
                  outside_target=x.is_target&~x.starts_inside_goal_radius,inside_goal=x.starts_inside_goal_radius)
    scopes.update({band:bins==k for k,band in enumerate(DIST)})
    for band,mask in scopes.items():
        y = o[mask]
        nt = len(y)
        ns,ni,nc = np.bincount(y,minlength=3)
        tab['strata'].append(dict(**info,band=band,n=nt,safe=ns,failed=ni+nc,incident=ni,clean_timeout=nc,
            failure_rate=(ni+nc)/nt if nt else None,share_of_failures=(ni+nc)/fail if fail else None,
            incident_rate=ni/nt if nt else None,clean_timeout_rate=nc/nt if nt else None))
    for entered in [False,True]:
        z = tx[tx.entered_3m==entered]
        ed = z.end_goal_distance
        tab['timeouts'].append(dict(**info,entered_3m=entered,n=len(z),of_clean_timeouts=len(tx),
            end_lt3=(ed<3).sum(),end_3_to_10=((ed>=3)&(ed<10)).sum(),end_ge10=(ed>=10).sum(),
            end_mean=ed.mean(),end_median=ed.median(),stationary=z.long_stationary.sum()))
    for step,part in x[tick>=0].groupby('first_incident_tick'):
        tab['incident_steps'].append(dict(**info,action=step+1,n=len(part),of_incidents=(o==1).sum(),
            collision=part.first_incident_collision.sum(),offroad=part.first_incident_offroad.sum()))
    ag = x.groupby(level=0).agg(n=('outcome','size'),safe=('safe_success','sum'),clean_timeout=('dnf','sum'))
    ag['failed'] = ag.n-ag.safe
    top = ag.reset_index().sort_values(['failed','scenario_id'],ascending=[False,True]).head(10)
    for i,v in enumerate(top.itertuples()):
        tab['top10'].append(dict(**info,rank=i+1,scenario_id=v.scenario_id,n=v.n,failed=v.failed,
            incident=v.failed-v.clean_timeout,clean_timeout=v.clean_timeout,failure_rate=v.failed/v.n,
            share_of_failures=v.failed/fail if fail else None))


def transition(tab, c, g0, t0, g1, t1, x, y, ci=None):
    mat = np.bincount(3*x+y,minlength=9).reshape(3,3)
    old,new = mat.sum(1),mat.sum(0)
    net = new[0]-old[0]
    rescue,loss = mat[1:,0].sum(),mat[0,1:].sum()
    assert net==rescue-loss==old[1]-new[1]+old[2]-new[2]
    head = dict(experiment='C_v12',cohort=c,source=g0,from_step=t0,destination=g1,to_step=t1,
                seed=int(g0[1]),n=len(y))
    for i,a in enumerate(OUTCOMES):
        for j,b in enumerate(OUTCOMES):
            tab['transitions'].append(dict(**head,initial=a,final=b,count=mat[i,j],source_n=old[i]))
    tab['paired'].append(dict(**head,rescued=rescue,lost=loss,net=net,net_pp=100*net/len(y),
        incident_reduction=old[1]-new[1],timeout_reduction=old[2]-new[2],incident_to_safe=mat[1,0],
        incident_to_timeout=mat[1,2],timeout_to_safe=mat[2,0],safe_to_timeout=mat[0,2],safe_to_incident=mat[0,1],
        low_pp=None if ci is None else ci[0],high_pp=None if ci is None else ci[1]))
    return mat


def late(tab,ref,g,z):
    f = (z!=0).sum(axis=1)
    fail = z[:,-1]!=0
    incident = (z==1).all(1)
    timeout = (z==2).all(1)
    categories = ['final_safe','last_only','mixed_before','always_incident','always_timeout','changed_type']
    cat = np.select([~fail,f==1,f<5,incident,timeout],categories[:5],default=categories[-1])
    counts = dict(zip(categories,[(cat==s).sum() for s in categories]))
    x = dict(experiment='C_v12',cohort='fixed',model=g,method=g[0],seed=int(g[1]),step=300000,
             n=len(z),failed_final=fail.sum(),**counts,**{f'failed_{j}':(f==j).sum() for j in range(6)})
    tab['persistence'].append(x)
    return pd.DataFrame(dict(experiment='C_v12',cohort='fixed',model=g,method=g[0],seed=int(g[1]),
                             from_step=260000,to_step=300000,failures=f,category=cat),index=ref.index).reset_index()


def candidates(tab,ref,c,kind,models,z,experiment='C_v12'):
    # Only fixed-size, prespecified sets enter this table.
    y = np.column_stack([z[g]==0 for g in models])
    ix = ref.index.get_level_values(0).factorize()[0]
    successes = y.sum(0)
    totals = np.zeros((256,len(models)),int)
    np.add.at(totals,ix,y)
    per_scene = totals.max(1).sum()
    once,always = y.any(1).sum(),y.all(1).sum()
    assert successes.max()<=per_scene<=once
    n = len(y)
    card = dict(experiment=experiment,cohort=c,step=300000,kind=kind,models='/'.join(models),
                k=len(models),n=n)
    flip = []
    for i,j in combinations(range(len(models)),2):
        f = (y[:,i]!=y[:,j]).sum()
        flip.append(f)
        tab['flips'].append(dict(**card,left=models[i],right=models[j],flips=f,rate=f/n))
    tab['complementarity'].append(dict(**card,best='/'.join(np.array(models)[successes==successes.max()]),
        best_n=successes.max(),best_rate=successes.max()/n,scene_n=per_scene,scene_rate=per_scene/n,
        once_n=once,once_rate=once/n,always_safe=always,partial=once-always,always_failed=n-once,
        flip_sum=sum(flip),flip_denominator=len(flip)*n,mean_flip=sum(flip)/(n*len(flip))))


def compare(tab,c,ref,z):
    hist = {}
    for version,cols in [('10',{'V8-A':'V8-A','V10-I':'I','V10-C':'C'}),('11',{'V11-D':'D','V11-B':'B'})]:
        p = ROOT.parent/f'C_v{version}'/'analysis'/f'outcomes_{c}.csv'
        if not p.is_file():
            continue
        a = read_table(p)
        for name,key in cols.items():
            col = a[f'{key}@300K']
            check(a.index.equals(ref.index) and col.isin(OUTCOMES).all(),'history alignment')
            hist[name] = col.to_numpy()=='safe'
            tab['history'].append(dict(cohort=c,experiment='C_v'+name[1:].split('-')[0],step=300000,seed=1,
                method=name.split('-')[1],model=name,n=len(col),**col.value_counts().to_dict()))
    trio = ['V8-A','V10-C','V10-I']
    if set(trio)<=hist.keys():
        candidates(tab,ref,c,'historical',trio,{k:(~v).astype(int) for k,v in hist.items()},'C_v8+C_v10')
    endpoint = {g:z[g,300000] for g in RUNS if (g,300000) in z}
    boot = None
    for s in '123':
        names = [m+s for m in 'RBD']
        for a,b in [('B','D'),('R','D'),('R','B')]:
            left,right = a+s,b+s
            if not {left,right}<=endpoint.keys():
                continue
            x,y = endpoint[left],endpoint[right]
            ci = None
            if (a,b)==('B','D'):
                if boot is None:
                    sys.path.insert(0,str(ROOT.parent))
                    from C_v7.analysis_cv7 import draws_for
                    ids,w = draws_for(ref)
                    idx = ids.get_indexer(ref.index.get_level_values(0))
                    boot = w[1:],idx,w[1:]@np.bincount(idx)
                wts,idx,den = boot
                change = (y==0).astype(int)-(x==0).astype(int)
                ci = np.quantile((wts@np.bincount(idx,weights=change))*100/den,[.025,.975])
            transition(tab,c,left,300000,right,300000,x,y,ci)
            candidates(tab,ref,c,'method_pair',[left,right],endpoint)
        if set(names)<=endpoint.keys():
            candidates(tab,ref,c,'across_methods',names,endpoint)
    for method in 'RBD':
        names = [method+s for s in '123']
        for pair in combinations(names,2):
            if set(pair)<=endpoint.keys():
                candidates(tab,ref,c,'seed_pair',pair,endpoint)
        if set(names)<=endpoint.keys():
            candidates(tab,ref,c,'across_seeds',names,endpoint)
    nine = [m+s for s in '123' for m in 'RBD']
    if set(nine)<=endpoint.keys():
        candidates(tab,ref,c,'all_nine',nine,endpoint)


def figure(mats):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    fp = Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    if fp.exists():
        plt.rcParams['font.family'] = FontProperties(fname=str(fp)).get_name()
    labels = ['安全到达','事故','无事故超时']
    fig,axes = plt.subplots(2,2,figsize=(9,7.2),layout='constrained')
    for ax,((i,j),m) in zip(axes.flat,mats.items()):
        row = m.sum(1,keepdims=True)
        rate = np.divide(m,row,out=np.zeros((3,3)),where=row>0)
        ax.imshow(rate,vmin=0,vmax=1,cmap='Blues',aspect='auto')
        for r,t in np.ndindex((3,3)):
            txt = f'{m[r,t]:,}\n{rate[r,t]:.1%}' if row[r,0] else '—'
            ax.text(t,r,txt,ha='center',va='center',fontsize=11,
                    color='white' if rate[r,t]>.56 else '#123548')
        ax.set_xticks(range(3),labels)
        ax.set_yticks(range(3),labels)
        ax.tick_params(length=0,pad=6)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(f'{i}K → {j}K',loc='left',fontsize=13)
    fig.suptitle('D1 固定集 · 1,802 辆首生车的结局转移\n行是旧节点，列是新节点。每格显示辆数和行内占比。',fontsize=14)
    fig.savefig(OUT/'transitions.png',dpi=170)
    plt.close(fig)


def report(tab):
    nodes = pd.DataFrame(tab['nodes'])
    strata = pd.DataFrame(tab['strata'])
    z = strata[(strata.model=='D1') & (strata.cohort=='fixed') & (strata.step==300000)].set_index('band')
    x = nodes[(nodes.model=='D1')&(nodes.cohort=='fixed')&(nodes.step==300000)].iloc[0]
    p = next(r for r in tab['persistence'] if r['model']=='D1')
    top = [r for r in tab['top10'] if r['model']=='D1' and r['cohort']=='fixed' and r['step']==300000]
    pairs = pd.DataFrame(tab['paired'])
    dp = pairs[(pairs.source=='D1')&(pairs.cohort=='fixed')]
    cp = pd.DataFrame(tab['complementarity'])
    hist = cp[(cp.cohort=='fixed')&(cp.kind=='historical')]
    gap = lambda f: math.ceil(f*x.n)-x.safe
    a = ['# M1 与 M2　哪些车反复失败','',
         f'本次读到 {len(nodes)} 个完整评估节点。每组只接收最终 JSON 已写出、逐车键唯一、场景和车辆齐全且结局一致的节点。'
         '同一场景集内按 scenario_id 与 track_id 排序，逐车比对地图、初距、是否指定车和是否圈内起步。'
         '所有分母保留圈内起步车。未完成节点不计失败。','',
         '[节点覆盖](vehicles/coverage.csv) · [逐节点汇总](vehicles/nodes.csv) · [固定集矩阵](vehicles/outcomes_fixed.csv) · '
         '[复评一矩阵](vehicles/outcomes_independent.csv) · [复评二矩阵](vehicles/outcomes_fresh.csv)','',
         '## D1 在固定集 300K 的失败','',
         f'安全到达 {x.safe:,}/{x.n:,}（{x.safe/x.n:.2%}），失败 {x.failed} 辆，'
         +('与原报 205 辆一致。' if x.failed==205 else f'比原报 205 辆相差 {x.failed-205:+d} 辆。')
         +f'仅碰撞 {x.collision_only}、仅出界 {x.offroad_only}、两者都有 {x.both}、无事故超时 {x.clean_timeout}。'
         f'全程出现过碰撞或出界即计事故，包括事故同帧到达。'
         f'达到 92% 和 93% 分别需要至少 {math.ceil(.92*x.n)} 和 {math.ceil(.93*x.n)} 辆安全到达，即各净增 {gap(.92)}、{gap(.93)} 辆。','',
         f'按首次事故分，碰撞 {x.first_collision} 辆，出界 {x.first_offroad} 辆。首步事故 {x.first_step}/{x.incident}，'
         f'其中碰撞 {x.first_step_collision}、出界 {x.first_step_offroad}。[发生步分布](vehicles/incident_steps.csv) 用动作序号 1 至 90，'
         '对应原 first_incident_tick 加 1。逐车表没有碰撞对象，无法区分碰撞对象类型。','',
         f'无事故超时车辆中，{x.never_3m} 辆全程未进入 3 米，{x.ever_3m} 辆曾进入，终点余距中位数 {x.end_median:.2f} 米，'
         f'均值 {x.end_mean:.2f} 米，{x.stationary} 辆曾连续至少 3 秒车速低于 0.5 米/秒。进入判据使用含初距的实际最小距离 <3 米。'
         '[超时分组](vehicles/timeouts.csv) 分列终点余距与静止。[逐车明细](vehicles/nodes/fixed_D1_300000.csv.gz) 保留原字段。','',
         '| 初距或子集 | 总车数 | 失败 | 失败率 | 占失败 | 事故数及比例 | 无事故超时数及比例 |',
         '|---|---:|---:|---:|---:|---:|---:|']
    for k,name in zip(DIST+['inside_goal','long','target','outside_target'],
                       ['<25 米','25–50 米','50–100 米','100–150 米','150–200 米','≥200 米','起步圈内','≥100 米','指定车','圈外指定车']):
        r = z.loc[k]
        a.append(f'| {name} | {r.n} | {r.failed} | {r.failure_rate:.2%} | {r.share_of_failures:.2%} | '
                 f'{r.incident}（{r.incident_rate:.2%}） | {r.clean_timeout}（{r.clean_timeout_rate:.2%}） |')
    a += ['','初距区间含下界，不含上界。末四行为可重叠的子集。'
          '下表按六个互斥距离层比较 25–50 米失败率在末五点的排名，同时列三套 300K 结果。重复观察同一批车和同一训练轨迹，按描述性差异解读。'
          '[各节点分层](vehicles/strata.csv)','',
          '| 组 | 固定集末五点高于全车 | 末五点最高或并列 | 固定集 300K | 复评一 300K | 复评二 300K |',
          '|---|---:|---:|---:|---:|---:|']
    for g in RUNS:
        s = strata[strata.model==g].pivot(index=['cohort','step'],columns='band',values='failure_rate')
        if not all(('fixed',t) in s.index for t in LATE):
            continue
        late_s = s.loc['fixed'].loc[list(LATE)]
        vals = [f"{s.loc[(c,300000),'25-50']:.2%} / {s.loc[(c,300000),'all']:.2%}" if (c,300000) in s.index else '—' for c in N]
        a += [f"| {g} | {(late_s['25-50']>late_s['all']).sum()}/5 | "
              f"{(late_s['25-50']==late_s[DIST].max(1)).sum()}/5 | "+' | '.join(vals)+' |']
    v,w = z.loc['25-50'],z.loc['>=200']
    final = strata[(strata.model=='D1')&(strata.step==300000)].pivot(
        index='cohort',columns='band',values='failure_rate')
    a += ['',f"表内百分比依次为 25–50 米组和全车的失败率。D1 在 {sum(final['25-50']>final['all'])}/{len(final)} 套场景的这一距离层高于全车水平。"
          f'固定集终点这一层的 {v.failed} 辆失败车中，{v.incident} 辆出过事故。≥200 米组仅有 {w.n} 辆，'
          f'{w.failed} 辆失败中有 {w.clean_timeout} 辆为无事故超时。','',
          '## 逐车变化','',
          '| D1 节点 | 事故转成功 | 超时转成功 | 成功转事故 | 成功转超时 | 救回 | 转失 | 净增 |',
          '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in dp.itertuples():
        a += [f'| {r.from_step//1000}K → {r.to_step//1000}K | {r.incident_to_safe} | {r.timeout_to_safe} | '
              f'{r.safe_to_incident} | {r.safe_to_timeout} | {r.rescued} | {r.lost} | {r.net:+d} |']
    n70 = nodes[(nodes.cohort=='fixed')&(nodes.model=='D1')&(nodes.step==70000)].clean_timeout.item()
    a += ['',f'70K 的 {n70} 辆无事故超时车中有 {dp[dp.from_step==70000].timeout_to_safe.item()} 辆在 100K 安全到达。'
          f'300K 的 {x.failed} 辆失败车中，{dp[dp.from_step==100000].lost.item()} 辆在 100K 曾安全到达。','',
          '![D1 固定集转移矩阵](vehicles/transitions.png)','',
          '[全量转移表](vehicles/transitions.csv) · [救回与转失](vehicles/paired.csv)','',
          '从 260K 到 300K，每隔 10K 评一次。D1 失败 0 到 5 次的车数依次为 '
          +'、'.join(str(p[f'failed_{i}']) for i in range(6))+'。'
          +f"终点失败车中，仅末次失败 {p['last_only']}，前四次有成有败 {p['mixed_before']}，"
          f"五次全败 {p['failed_5']}（{p['failed_5']/x.failed:.1%}）。"
          f"五次均事故 {p['always_incident']}，五次均无事故超时 {p['always_timeout']}，"
          f"持续失败但类型有变化 {p['changed_type']}。终点失败既有持续部分，也有随节点变化的部分。"
          '[各组频数](vehicles/persistence.csv) · [逐车频数](vehicles/persistence_by_car.csv)','',
          f'按失败数排序，前十场景贡献 {sum(v["failed"] for v in top)}/{x.failed} 次失败。'
          '同数时按场景编号升序排列。车数和失败率均影响排名。','',
          '| 场景 | 失败 / 车数 | 失败率 | 占总失败 |','|---|---:|---:|---:|']
    for v in top:
        a += [f"| {v['scenario_id']} | {v['failed']} / {v['n']} | {v['failure_rate']:.2%} | {v['share_of_failures']:.2%} |"]
    a += ['','[逐节点前十场景](vehicles/top10.csv)','',
          '## 300K 的跨策略与跨种子比较','',
          '以下每一行只在该名单内配对。救回与转失分别指失败转安全到达、反向转移。'
          '净增等于事故数减少量加无事故超时数减少量。B→D 区间按场景联合有放回重抽 20,000 次，'
          '复用原 draws_for 的同一组抽样，给出净增百分点的 95% 百分位区间，仅描述场景不确定性。','']
    q = pairs[pairs.source!=pairs.destination]
    if q.empty:
        a += ['尚无同种子、同名单、同为 300K 的两个可比模型，无法报告模型间转移。','']
    else:
        a += ['| 场景集 | 方向 | 救回 / 转失 | 事故→成功 | 事故→超时 | 成功→超时 | 成功→事故 | 净增 / 总数 | 差值与区间（百分点） |',
              '|---|---|---:|---:|---:|---:|---:|---:|---:|']
        for r in q.itertuples():
            interval = f' [{r.low_pp:+.2f}, {r.high_pp:+.2f}]' if pd.notna(r.low_pp) else ''
            a += [f'| {r.cohort} | {r.source}→{r.destination} | {r.rescued} / {r.lost} | {r.incident_to_safe} | '
                  f'{r.incident_to_timeout} | {r.safe_to_timeout} | {r.safe_to_incident} | {r.net:+d} / {r.n} | {r.net_pp:+.2f}{interval} |']
        a += ['']
    a += ['以三个同种子方法和三个同方法种子为主要可比候选集。每组三对翻转率的平均分母为 3 倍全车数。'
          'A1 只作机制对照。两个候选的比较另列，不能与三候选结果直接对比。'
          '整场事后择优和逐车至少成功一次均不可作部署分数。全车共用策略时周车行为也会变化。','']
    for c in N:
        w = cp[cp.cohort==c]
        if not (w.kind=='all_nine').any():
            a += [f'- {c} 尚未齐备九个模型，无法判断跨方法翻转是否超过跨种子波动。']
        else:
            u,v = [w[w.kind==k].mean_flip.mean() for k in ('across_methods','across_seeds')]
            h = w[w.kind=='all_nine'].iloc[0]
            a += [f'- {c} 跨方法平均翻转 {u:.2%}，跨种子 {v:.2%}，相差 {(u-v)*100:+.2f} 个百分点。'
                  f'九模型全部成功、部分成功、始终失败分别为 {h.always_safe}、{h.partial}、{h.always_failed} 辆。'
                  '描述性差异不足以证明方法有独特专长。']
    groups = cp[(cp.experiment=='C_v12') & (cp.k>=3)]
    if not groups.empty:
        a += ['','| 场景集 | 候选组 | 最佳单组 | 事后整场择优 | 至少一次 | 平均翻转 |',
              '|---|---|---:|---:|---:|---:|']
        for r in groups.itertuples():
            a += [f'| {r.cohort} | {r.models} | {r.best} {r.best_n}/{r.n} | {r.scene_n}/{r.n} | '
                  f'{r.once_n}/{r.n} | {r.mean_flip:.2%} |']
    a += ['','[候选集合与事后择优](vehicles/complementarity.csv) · [逐对翻转](vehicles/flips.csv)','',
          '## 历史复核','']
    if not hist.empty:
        h = hist.iloc[0]
        vals = (h.always_safe,h.partial,h.always_failed)
        a += [f'从 C_v10 已存固定集结局矩阵读取 V8-A、V10-C、V10-I 的 300K 列。均成功、有成有败、均失败为 '
              + '、'.join(map(str,vals))+' 辆，'+('与参照一致。' if vals==(1511,219,72) else '与参照不同，详见历史表所用版本与分母。')]
    a += ['历史评估均为 Seed 1，另从 C_v11 结局矩阵读取 B 和 D。仅供参照，不参与 C_v12 标签。'
          '[三套名单的历史汇总](vehicles/history.csv)','',
          '| 固定集 300K | 安全到达 | 事故 | 无事故超时 |','|---|---:|---:|---:|']
    for h in tab['history']:
        if h['cohort']=='fixed':
            a += [f"| {h['model']} | {h['safe']} / {h['n']} | {h['incident']} | {h['clean_timeout']} |"]
    (HOME/'vehicles.md').write_text('\n'.join(a)+'\n')


def run():
    (OUT/'nodes').mkdir(exist_ok=True,parents=True)
    tab = defaultdict(list)
    coverage = []
    complete = []
    mats = {}
    previous = {}
    # Only newly committed nodes require reading the source CSV and individual diagnostics.
    for name in ['nodes','strata','timeouts','incident_steps','top10']:
        p = OUT/f'{name}.csv'
        if p.is_file():
            d = pd.read_csv(p,dtype={'scenario_id':str})
            previous[name] = {k:v.to_dict('records') for k,v in d.groupby(['cohort','model','step'])}
    for c in N:
        z,ref = {},None
        times = TIMES if c=='fixed' else (300000,)
        for g in RUNS:
            for t in times:
                info = dict(experiment='C_v12',cohort=c,model=g,method=g[0],seed=int(g[1]),step=t)
                cache = OUT/'nodes'/f'{c}_{g}_{t}.csv.gz'
                old = cache.stat().st_mtime_ns if cache.exists() else None
                try:
                    x = node(c,g,t,ref)
                except (ValueError,OSError,KeyError) as error:
                    coverage.append(dict(**info,status='excluded',reason=str(error)))
                    continue
                if x is None:
                    coverage.append(dict(**info,status='pending'))
                    continue
                coverage.append(dict(**info,status='complete',n=len(x),scenes=256))
                if ref is None:
                    ref = x[ID]
                z[g,t] = x.outcome.to_numpy(dtype=int)
                key = (c,g,t)
                if len(previous)==5 and key in previous['nodes'] and cache.stat().st_mtime_ns==old:
                    for name in previous:
                        tab[name].extend(previous[name].get(key,[]))
                else:
                    summarize(x,info,tab)
            if c=='fixed':
                for i,j in [(50,70),(70,100),(100,300),(200,300)]:
                    if (g,i*1000) in z and (g,j*1000) in z:
                        m = transition(tab,c,g,i*1000,g,j*1000,z[g,i*1000],z[g,j*1000])
                        if g=='D1':
                            mats[i,j] = m
                if all((g,k) in z for k in LATE):
                    complete.append(late(tab,ref,g,np.column_stack([z[g,k] for k in LATE])))
        if ref is not None:
            write_csv('outcomes_'+c,ref.join(pd.DataFrame({f'{g}@{t}':OUTCOMES[o] for (g,t),o in z.items()},
                      index=ref.index)).reset_index())
            compare(tab,c,ref,z)
    write_csv('coverage',coverage)
    for name,data in tab.items():
        write_csv(name,data)
    if complete:
        write_csv('persistence_by_car',pd.concat(complete,ignore_index=True))
    if len(mats)==4 and complete:
        figure(mats)
        report(tab)
    print('Vehicle nodes',len(tab['nodes']),'excluded:',[r for r in coverage if r['status']=='excluded'][:3])


if __name__=='__main__':
    run()
