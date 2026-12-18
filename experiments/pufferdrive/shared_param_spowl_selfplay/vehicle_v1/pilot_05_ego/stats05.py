"""Pilot 05: read-only aggregation of closed-loop rows. No simulation or checkpoint loading."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'tables'
REP = ROOT / 'reports'
P3 = ROOT.parent / 'pilot_03_actor'
SETS = ('fixed', 'independent', 'fresh')
KEY = ['cohort', 'scenario_id', 'track_id']
FLAGS = ('safe', 'success', 'incident', 'collision', 'offroad', 'dnf', 'timeout', 'first_col', 'first_off', 'long_stop')
OUTCOMES = ('safe', 'incident', 'dnf')
CONT = ('speed', 'completion', 'end_distance', 'steps', 'arrival_s', 'safe_arrival_s')
FRAME = ('long_acc','lat_acc','jerk','steer_rate','actor_ms')
DRAWS, SEED = 20000, 20261119
MODELS = {'R0':(330000,'raw'), **{f'{v}{k}': (k*1000,v) for k in [340,345,350] for v in ['raw','ema']}}
TITLES = {k: ('R0 330K' if k=='R0' else f"{step//1000}K {v if v=='raw' else 'EMA'}")
          for k,(step,v) in MODELS.items()}
MODES = {'self_all':'全车自博弈', 'self_sdc':'自博弈指定自车', 'ego':'WOMD 回放自车'}
POPS = {'all':'全部','outside':'圈外','long':'≥100 m','short':'<100 m','0_20':'0–20 m','20_50':'20–50 m',
        '50_100':'50–100 m','100_150':'100–150 m','150_plus':'≥150 m'}


def put(path, txt):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(txt,encoding='utf-8')
    tmp.replace(path)


def save(name, df):
    put(OUT / f'{name}.csv',df.to_csv(index=False))


def csv(p):
    return pd.read_csv(p,dtype={'scenario_id':str,'track_id':'int64'})


def manifests():
    parts=[]
    for c in SETS:
        d=csv(ROOT.parent/'manifests'/f'{c}.csv').assign(cohort=c)
        assert not d.duplicated(KEY).any()
        sdc=d[d.is_sdc]
        if (d.is_sdc!=d.is_target).any() or sdc.scenario_id.nunique()!=d.scenario_id.nunique() or sdc.scenario_id.duplicated().any():
            raise ValueError(f'{c}: manifest SDC identity mismatch, see native validation before pairing')
        parts.append(d)
    return pd.concat(parts,ignore_index=True).set_index(KEY).sort_index()


def validate(d, expected, source):
    assert not d.duplicated(KEY).any(), source
    d=d.set_index(KEY).sort_index()
    if not d.index.equals(expected.index):
        raise ValueError((source, 'missing',expected.index.difference(d.index).tolist(),
                          'extra', d.index.difference(expected.index).tolist()))
    for field in ['map_id','is_target','starts_inside_goal_radius']:
        assert d[field].equals(expected[field]), (source,field)
    assert np.allclose(d.start_goal_distance, expected.initial_distance, rtol=0, atol=2e-4),source
    d['is_sdc']=expected.is_sdc
    for name, condition in dict(incident=d.collision|d.offroad, safe=d.success&~d.incident,
        dnf=d.timeout&~d.incident, timeout=~d.success, first_off=d.first_event==2,
        first_col=d.first_event==1).items():
        if name in d: assert d[name].equals(condition),(source,name)
        d[name]=condition
    assert (d.first_col|d.first_off).equals(d.incident)
    assert not ((d.first_col&~d.collision)|(d.first_off&~d.offroad)).any()
    assert d[list(OUTCOMES)].sum(axis=1).eq(1).all()
    assert np.isfinite(d[['speed','completion','end_distance','steps']]).all().all()
    assert d.steps.between(1,90).all()
    d['arrival_s']=(d.steps*.1).where(d.success)
    d['safe_arrival_s']=(d.steps*.1).where(d.safe)
    d['outcome']=d[list(OUTCOMES)].idxmax(axis=1)
    return d.reset_index()


def read_self(label, manifest):
    step,v=MODELS[label]
    legacy=label=='R0'
    base=P3/'eval'/'R0'/'330000' if legacy else ROOT/'eval'/'R0-LR'/str(step)
    parts=[]
    for c in SETS:
        src=base/c if legacy else base/c/v
        d=csv(src/'A_all'/'vehicles.csv').assign(cohort=c)
        d=d.rename(columns=dict(episode_length='steps',long_stationary='long_stop',route_completion='completion',
                                end_goal_distance='end_distance',average_speed='speed',safe_success='safe'))
        d['return_ddr']=d.ddr_v4_return
        parts.append(d)
    d=pd.concat(parts,ignore_index=True)
    if legacy:
        # Actual third-pilot comparison table. The archived detailed vehicles files fill efficiency metrics.
        old=csv(P3/'tables'/'vehicles.csv')
        old=old[old.label=='R0'].set_index(KEY).sort_index()
        detail=d.set_index(KEY).sort_index()
        assert old.index.equals(detail.index)
        for f in ['is_target','starts_inside_goal_radius','safe','success','timeout','incident','dnf','collision','offroad','long_stop','speed']:
            assert np.allclose(old[f],detail[f],rtol=0,atol=1e-10), f
        d=old.join(detail[['steps','completion','end_distance']]).reset_index()
        assert len(d)==4511 and d.safe.sum()==4138
    cols=KEY+['map_id','is_target','start_goal_distance','starts_inside_goal_radius','first_event',
              'speed','steps','completion','end_distance','return_ddr',*FLAGS]
    return validate(d[[k for k in cols if k in d]],manifest,'self/'+label)


def self_times(label,d):
    """Associate a batched call with vehicles still in the first life at that tick."""
    step,v=MODELS[label]
    legacy=label=='R0'
    base=P3/'eval'/'R0'/'330000' if legacy else ROOT/'eval'/'R0-LR'/str(step)
    records=[]
    for c in SETS:
        src=base/c if legacy else base/c/v
        times=csv(src/'A_all'/'latency.csv')
        ids=json.loads((ROOT.parent/'manifests'/f'{c}.json').read_text())['map_ids']
        slots={mid: i//16*16 for i,mid in enumerate(ids)}
        part=d[d.cohort==c]
        for offset,block in part.groupby(part.map_id.map(slots)):
            sub=times[times.offset==offset]
            assert np.array_equal(sub.tick,np.arange(len(sub))) and block.steps.max()<=len(sub)
            records.append((block.index.to_numpy(),block.steps.to_numpy(),sub.actor_ms.to_numpy()))
    return records


def read_ego(label, manifest):
    step,v=MODELS[label]
    parts=[]; samples=[]
    for c in SETS:
        base=ROOT/'eval'/'ego'/str(step)/c/v
        d=csv(base/'vehicles.csv').assign(cohort=c)
        with np.load(base/'samples.npz') as f:
            idx=f['vehicle_idx'].astype(int).reshape(-1)
            assert np.array_equal(np.bincount(idx,minlength=len(d)),d.steps.to_numpy()),(label,c)
            a=pd.DataFrame({k:np.abs(f[k].reshape(-1)) for k in FRAME})
            a['call_idx']=f['call_idx'].reshape(-1)
            a['cohort']=c
            a['scenario_id']=d.scenario_id.to_numpy()[idx]
            assert a.groupby('call_idx').actor_ms.nunique().max()<=1
        samples.append(a)
        parts.append(d)
    ego=validate(pd.concat(parts,ignore_index=True),manifest[manifest.is_sdc],label)
    frames=pd.concat(samples,ignore_index=True)
    frame_key=pd.MultiIndex.from_frame(frames[['cohort','scenario_id']])
    ego_key=pd.MultiIndex.from_frame(ego[['cohort','scenario_id']])
    frames['row']=ego_key.get_indexer(frame_key)
    assert frames.row.min()>=0
    return ego,frames


def masks(d):
    dist=d.start_goal_distance.to_numpy()
    return dict(all=np.ones(len(d),bool),outside=~d.starts_inside_goal_radius.to_numpy(),
                long=dist>=100,short=dist<100,**{'0_20':dist<20,'20_50':(dist>=20)&(dist<50),
                '50_100':(dist>=50)&(dist<100),'100_150':(dist>=100)&(dist<150),'150_plus':dist>=150})


def subsets(d, quick):
    for c in ('pooled',*SETS):
        cohort=(d.cohort==c).to_numpy() if c!='pooled' else np.ones(len(d),bool)
        for p,mask in masks(d).items():
            if quick and p not in ('all','outside','long','short'): continue
            yield c,p,cohort&mask


def summarize(mode,label,d,frames,quick):
    latency=self_times(label,d) if mode!='ego' and not quick else None
    for c,p,w in subsets(d,quick):
        part=d[w]
        row=dict(mode=mode,label=label,step=MODELS[label][0],variant=MODELS[label][1],cohort=c,population=p,n=len(part))
        for name in FLAGS:
            row[name+'_n']=int(part[name].sum())
            row[name]=100*part[name].mean()
        for name in CONT:
            row[name]=part[name].mean()
        if frames is not None:
            sub=frames[w[frames.row.to_numpy()]]
            for name in FRAME:
                x=(sub.drop_duplicates(['cohort','call_idx']) if name=='actor_ms' else sub)[name].dropna().to_numpy()
                row[name+'_n']=len(x)
                row[name]=x.mean() if len(x) else np.nan
                row[name+'_p95']=np.quantile(x,.95) if len(x) else np.nan
        elif latency is not None:
            ms=np.concatenate([t[:lengths[w[ix]].max(initial=0)] for ix,lengths,t in latency])
            row.update(actor_ms_n=len(ms),actor_ms=ms.mean() if len(ms) else np.nan,
                       actor_ms_p95=np.quantile(ms,.95) if len(ms) else np.nan)
        yield row


def table(header,items):
    fmt=lambda row:'|'+'|'.join(map(str,row))+'|'
    return '\n'.join([fmt(header),fmt(['---']+['---:']*(len(header)-1)),*(fmt(row) for row in items)])


def counts(m, group, label, c='pooled', p='all'):
    r=m.loc[group,label,c,p]
    return [r.n, f"{int(r.safe_n)}/{int(r.n)}（{r.safe:.2f}%）", *[f"{r[x]:.2f}" for x in (
            'success','incident','collision','offroad','dnf','timeout')]]


def baseline(m, pair):
    hdr=['330K 评估方式','车辆','无事故到达','到达 %','事故 %','碰撞 %','出界 %','无事故超时 %','全部超时 %']
    rows=[[MODES[k]+' · '+POPS[p],*counts(m,k,'R0','pooled',p)] for p in ('all','outside','long','short')
          for k in (MODES if p=='all' else ('self_sdc','ego'))]
    text=['# R0 330K · 训练前的自车闭环对照',table(hdr,rows),
          '每套 256 个场景。自博弈采用第三轮逐车结果，日志回放由 R0 单独控制 SDC。总到达和全部超时包含有事故的车辆，首生结局按无事故到达、事故、无事故超时三类互斥统计。碰撞和出界可重叠。',
          '### 同一 SDC 的配对变化',
          '以下为 WOMD 回放减自博弈，按场景集分层配对重采样 20,000 次。差值与 95% 区间单位为百分点。']
    rows=[]
    for p in ('outside','all','long','short'):
        for c in ('pooled',*SETS):
            q=pair.loc['R0_ego-self_sdc',c,p,'safe']
            rows.append([c,POPS[p],int(q.n),int(q.right_n),int(q.left_n),int(q.gain),int(q.loss),int(q.net),
                         f'{q.delta:+.2f} [{q.lo:+.2f}, {q.hi:+.2f}]'])
    text.append(table(['集合','人群','车辆','自博弈成功','回放成功','新增','损失','净增','配对差'],rows))
    return '\n\n'.join(text)+'\n'

def comparisons(data, quick):
    # Same keyed first-life vehicle in every column, no candidate filtering.
    pairs={'R0_ego-self_sdc':(data['ego','R0'],data['self_sdc','R0'])}
    if not quick:
        for a,b in [('raw350','R0'),('ema350','R0'),('ema350','raw350')]:
            pairs[f'{a}-{b}']=(data['ego',a],data['ego',b])
    rng=np.random.default_rng(SEED)
    ref=data['ego','R0']
    flips=[]
    for name,(lhs,rhs) in pairs.items():
        assert lhs[KEY].equals(rhs[KEY]) and lhs[KEY].equals(ref[KEY])
        a=lhs[KEY+['start_goal_distance','starts_inside_goal_radius']].copy()
        a['contrast']=name
        a['left']=lhs.outcome
        a['right']=rhs.outcome
        a['gain']=(lhs.safe&~rhs.safe).astype(int)
        a['loss']=(~lhs.safe&rhs.safe).astype(int)
        a['net']=a.gain-a.loss
        flips.append(a)
    results=[]
    fields=(*FLAGS,'speed','completion','end_distance')
    for p in ('outside','all','long','short'):
        mask=masks(ref)[p]
        pooled=[]
        for c in SETS:
            w=mask&(ref.cohort.to_numpy()==c)
            n=w.sum()
            if not n:continue
            # Every member of a comparison sees the same scene multiplicities.
            # One SDC per scenario, fixed stratum sizes within the reported population.
            weights=rng.multinomial(n, np.full(n,1/n),size=DRAWS).astype(np.float64)
            mat=np.hstack([lhs.loc[w,list(fields)].to_numpy(float)-rhs.loc[w,list(fields)].to_numpy(float)
                           for lhs,rhs in pairs.values()])
            delta=(weights@mat).reshape(DRAWS,len(pairs),len(fields))
            pooled.append((c,delta,w))
        for c,draws,w in [*pooled,('pooled',sum(x[1] for x in pooled),mask)]:
            n=int(w.sum())
            for i,(name,(lhs,rhs)) in enumerate(pairs.items()):
                left=lhs.loc[w,list(fields)].to_numpy(float)
                right=rhs.loc[w,list(fields)].to_numpy(float)
                gain=(left[:,0]>right[:,0]).sum()
                loss=(left[:,0]<right[:,0]).sum()
                scale=np.array([100. if f in FLAGS else 1. for f in fields])
                lo,hi=np.quantile(draws[:,i,:]/n*scale,[.025,.975],axis=0)
                for j,k in enumerate(fields):
                    x=float(left[:,j].mean()*scale[j]); y=float(right[:,j].mean()*scale[j])
                    row=dict(contrast=name,cohort=c,population=p,metric=k,n=n,
                             unit='pp' if k in FLAGS else {'speed':'m/s','completion':'fraction','end_distance':'m'}[k],
                             left_value=x,right_value=y,delta=x-y,lo=lo[j],hi=hi[j],resamples=DRAWS,seed=SEED)
                    if k in FLAGS:
                        row.update(left_n=int(left[:,j].sum()),right_n=int(right[:,j].sum()),
                                   net=int(left[:,j].sum()-right[:,j].sum()))
                    if k=='safe':row.update(gain=int(gain),loss=int(loss))
                    results.append(row)
    return pd.DataFrame(results),pd.concat(flips,ignore_index=True)


def collect(quick):
    manifest=manifests()
    data={}; summaries=[]; cars=[]
    for label in (['R0'] if quick else MODELS):
        ego,frames=read_ego(label,manifest)
        data['ego',label]=ego
        if label in ('R0','raw350','ema350'):
            allcars=read_self(label,manifest)
            data['self_all',label]=allcars
            data['self_sdc',label]=allcars[allcars.is_sdc].reset_index(drop=True)
        for mode in MODES:
            if (mode,label) not in data:continue
            d=data[mode,label]
            summaries.extend(summarize(mode,label,d,frames if mode=='ego' else None,quick))
            if mode!='self_sdc':
                cars.append(d.assign(mode=mode,label=label,step=MODELS[label][0],variant=MODELS[label][1]))
    m=pd.DataFrame(summaries)
    pairs,transitions=comparisons(data,quick)
    prefix='initial_' if quick else ''
    save(prefix+'metrics',m)
    save(prefix+'paired',pairs)
    save(prefix+'transitions',transitions)
    save(prefix+'vehicles',pd.concat(cars,ignore_index=True))
    m=m.set_index(['mode','label','cohort','population'])
    pairs=pairs.set_index(['contrast','cohort','population','metric'])
    if quick:
        txt=baseline(m,pairs)
        put(REP/'initial.md',txt)
        print(txt)
    return m,pairs


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--initial',action='store_true',help='330K self-play vs WOMD only')
    args=parser.parse_args()
    m,pairs=collect(args.initial)
    if not args.initial:
        import sys
        from stats05_report import write_summary
        write_summary(sys.modules[__name__],m,pairs)

if __name__=='__main__':
    main()
