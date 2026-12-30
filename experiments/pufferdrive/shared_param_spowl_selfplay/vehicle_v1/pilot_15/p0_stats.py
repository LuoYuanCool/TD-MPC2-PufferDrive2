"""Pilot15 P0. Read simulation CSVs only. Run locally with python -B p0_stats.py [I909 ...].

Signals: count/n and pooled count raw observations. Mean and the percentile
interval give equal weight to map identities after averaging within a map over
its observations (including repeated parents in merged tables). Hit_maps counts
unique maps with a positive binary flag. Window rows include b=T. Interaction
rows exclude b=T. Prep requires a positive window ending strictly before the
first successful prefix. No_delta requires every adjacent difference to vanish.
"""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
import sys
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent/'out'
ID = ['map_id','scenario_id','track_id']
META = ID+['bearing_deg','initial_distance','orig','orig_end','allfail']
METHODS = ['random','matched','single','multi']
BOOT = 3000


def read(path):
    return pd.read_csv(path,dtype={'scenario_id':str})


@lru_cache(maxsize=6)
def weights(n):
    return np.random.default_rng(15003).multinomial(n,np.full(n,1/n),size=BOOT).astype(float)


def ci(x):
    return np.quantile(x,[.025,.975]) if len(x) else [np.nan,np.nan]


def groups(x):
    d = x.initial_distance
    big = x.bearing_deg.abs()>=25
    return dict(all=np.ones(len(x),bool),any_teacher=x.allfail==0,all_fail=x.allfail==1,
                collision=x.orig==1,offroad=x.orig==2,incident=x.orig.isin([1,2]),timeout=x.orig==3,
                turn=(d<100)&big,near_turn=(d<30)&big,small=(d<100)&~big,long=d>=100)


def summary(dest,labels,ids,stats):
    """Store pooled observations as well as equal-map estimates and map bootstrap intervals."""
    mids,rev = np.unique(ids,return_inverse=True)
    if not len(mids):
        return
    val = np.stack([np.asarray(v,float) for v in stats.values()],axis=1)
    totals = np.zeros((len(mids),val.shape[1]))
    n = np.zeros_like(totals)
    np.add.at(totals,rev,np.nan_to_num(val))
    np.add.at(n,rev,np.isfinite(val))
    avg = totals/n.clip(min=1)
    w = weights(len(mids))
    den = w @ (n>0)
    boot = (w @ avg)/den.clip(min=1)
    for j,name in enumerate(stats):
        use = n[:,j]>0
        lo,hi = ci(boot[den[:,j]>0,j]) if use.sum()>1 else (np.nan,np.nan)
        binary = np.asarray(stats[name]).dtype==np.bool_
        dest.append(dict(**labels,metric=name,n=int(n[:,j].sum()),maps=int(use.sum()),
                         count=int(totals[:,j].sum()) if binary else None,
                         hit_maps=int((totals[:,j]>0).sum()) if binary else None,
                         pooled=totals[:,j].sum()/n[:,j].sum() if use.any() else np.nan,
                         mean=avg[use,j].mean() if use.any() else np.nan,lo=lo,hi=hi))


def by_map(d,ids):
    x = d.groupby('map_id').agg(attempts=('rank','size'),changed=('changed','sum'),
        wins=('win','sum'),hand_wins=('handwin','sum'),steps=('end','sum'),
        same=('same','sum'),unchanged_win=('unchanged_win','sum')).reindex(ids,fill_value=0)
    x['covered'] = x.wins.gt(0).astype(int)
    x['returned'] = x.hand_wins.gt(0).astype(int)
    return x


def coverage(scores,pairs,protocol,sets,meta,full=False):
    # In pooled tables a failed (parent, map) is the opportunity, but a map
    # is the resampling cluster. Include the distinct-map union separately.
    for group,sel in groups(meta).items():
        n = int(sel.sum())
        if not n or (not full and group not in ['all','all_fail','any_teacher']):
            continue
        mids,rev = np.unique(meta.loc[sel].index.get_level_values('map_id'),return_inverse=True)
        wm = weights(len(mids))
        w = wm if n==len(mids) and np.array_equal(rev,np.arange(n)) else wm[:,rev]
        den = w.sum(1)
        scoped = {}
        for label,results in sets.items():
            d = results.loc[sel]
            scoped[label] = d
            s = d.sum()
            by_id = d.groupby(level='map_id')
            ordered = by_id.wins.sum().sort_values(ascending=False)
            share = ordered/s.wins if s.wins else ordered*np.nan
            cv = w @ d.covered.to_numpy()
            steps = w @ d.steps.to_numpy()
            lo,hi = ci(100*cv/den)
            union = by_id.covered.max()
            u0,u1 = ci(100*(wm @ union.to_numpy())/len(mids))
            e0,e1 = ci(cv[steps>0]*1e6/steps[steps>0])
            scores.append(dict(protocol=protocol,method=label,group=group,failed_maps=n,
                distinct_maps=len(mids),covered_maps=union.sum(),returned_maps=by_id.returned.max().sum(),
                union_per100=100*union.mean(),union_lo=u0,union_hi=u1,
                equal_map_per100=100*by_id.covered.mean().mean(),
                visited=int((d.attempts>0).sum()),**s.to_dict(),
                resolved_without_return=s.covered-s.returned,base_steps=int(meta.loc[sel,'orig_end'].sum()),
                success_rate=s.wins/s.attempts if s.attempts else None,
                per100=100*s.covered/n,lo=lo,hi=hi,
                per_million=s.covered*1e6/s.steps if s.steps else None,eff_lo=e0,eff_hi=e1,
                max_wins=ordered.iloc[0],top1=share.iloc[0],top3=share.head(3).sum(min_count=1),
                hhi=share.pow(2).sum(min_count=1),effective_maps=1/share.pow(2).sum() if s.wins else None))
        comparisons = [('multi','single'),('multi','matched'),('single','matched'),
                       ('multi','random'),('single','random'),('matched','random'),('hist','random_first')]
        for a,b in comparisons:
            if a not in scoped or b not in scoped:
                continue
            x,y = scoped[a],scoped[b]
            for metric in ['covered','returned']:
                diff = x[metric]-y[metric]
                lo,hi = ci(100*(w @ diff.to_numpy())/den)
                map_diff = diff.groupby(level='map_id').mean()
                union = x[metric].groupby(level='map_id').max()-y[metric].groupby(level='map_id').max()
                m0,m1 = ci(100*(wm @ map_diff.to_numpy())/len(mids))
                u0,u1 = ci(100*(wm @ union.to_numpy())/len(mids))
                pairs.append(dict(protocol=protocol,group=group,contrast=a+'-'+b,metric=metric,
                    distinct_maps=len(mids),equal_map_pp=100*map_diff.mean(),equal_map_lo=m0,equal_map_hi=m1,
                    union_left_only=(union>0).sum(),union_right_only=(union<0).sum(),
                    union_pp=100*union.mean(),union_lo=u0,union_hi=u1,
                    failed_maps=n,left=x[metric].sum(),right=y[metric].sum(),only_left=(diff>0).sum(),
                    only_right=(diff<0).sum(),net=diff.sum(),delta_pp=100*diff.mean(),lo=lo,hi=hi))


def candidates(path,stats,screen,pooled):
    def measure(labels,ids,metrics):
        summary(stats,labels,ids,metrics)
        pooled.setdefault(tuple(labels.items()),[]).append(
            pd.DataFrame({k:np.asarray(x) for k,x in metrics.items()},index=np.asarray(ids)))
    d = read(path/'candidates.csv')
    meta = d[META].drop_duplicates().set_index('map_id').sort_index()
    assert not meta.index.has_duplicates and meta.orig.isin([1,2,3]).all()
    roster = read(ROOT/'train.csv').set_index('map_id').loc[meta.index]
    assert meta[['scenario_id','track_id']].equals(roster[['scenario_id','track_id']])
    d['win'] = d.y.eq(0)&d.changed.eq(1)
    d['handwin'] = d.win&d.hand.eq(1)
    d['same'] = d.y.eq(d.orig)
    d['unchanged_win'] = d.y.eq(0)&~d.win
    assert not d.duplicated(['method','map_id','rank']).any()
    blocks = {k:p.sort_values(['map_id','rank']) for k,p in d.groupby('method')}
    scores,pairs = [],[]
    bundles = {}
    def add(protocol,sets,roster=meta,full=False):
        bundles[protocol] = (roster,sets,full)
        coverage(scores,pairs,protocol,sets,roster,full)
    maps = meta.copy()
    programs = {k:by_map(v,meta.index) for k,v in blocks.items()}
    for key,x in programs.items():
        maps = maps.join(x.add_prefix(key+'_'))
    maps.to_csv(path/'p0_maps.csv')
    add('all',programs,full=True)
    keep = meta.index.difference(screen)
    if len(screen):
        add('unscreened',{k:v.loc[keep] for k,v in programs.items()},meta.loc[keep],True)
    if (path/'chosen.csv').is_file():
        chosen = read(path/'chosen.csv')
        assert not chosen.map_id.duplicated().any()
        assert set(chosen.map_id)==set(programs['multi'].query('covered==1').index)
        assert (chosen.y.eq(0)&chosen.changed.eq(1)).all()
        measure(dict(kind='chosen',width=0,group='all'),chosen.map_id,
                {**{t:chosen.teacher.eq(t) for t in ['D300','C275','C300','P350']},
                 'returned':chosen.hand.eq(1),'all_fail':chosen.allfail.eq(1)})
    if {'hist','random'}<=blocks.keys():
        r = blocks['random']
        first = r.groupby('map_id').win.cumsum()-r.win.astype(int)==0
        add('first',dict(hist=programs['hist'],random_first=by_map(r[first],meta.index)))
    if set(METHODS)<=blocks.keys():
        # A single prespecified order shared across methods. Stop *before*
        # crossing the common step budget. Retain maps with zero completed visits.
        order = pd.Series(np.random.default_rng(15002).permutation(len(meta)),index=meta.index)
        def cost_match(protocol,ids):
            cap = min(programs[k].loc[ids,'steps'].sum() for k in METHODS)
            capped = {}
            for k in METHODS:
                r = blocks[k][blocks[k].map_id.isin(ids)]
                r = r.assign(order=r.map_id.map(order)).sort_values(['rank','order'])
                capped[k] = by_map(r[r.end.cumsum()<=cap],ids)
            add(protocol,capped,meta.loc[ids])
        cost_match('equal_steps',meta.index)
        if len(screen):
            cost_match('unscreened_equal_steps',keep)
    if {'single','multi'}<=blocks.keys():
        # If a slot occurs repeatedly, pair in rank order, never by outcome.
        slot = ['map_id','start','h']
        m = blocks['multi']
        query = {k:d.assign(occ=d.groupby(slot).cumcount()).set_index(slot+['occ'])
                 for k,d in blocks.items() if k in ('single','multi','matched')}
        common = query['multi'].index
        for x in query.values():
            common = common.intersection(x.index)
        if len(common):
            aligned = {k:x.loc[common].reset_index() for k,x in query.items()}
            ids = meta.index.intersection(aligned['single'].map_id)
            add('matched', {k:by_map(x,ids) for k,x in aligned.items()},meta.loc[ids],True)
            for group,sel in groups(meta.loc[ids]).items():
                mask = common.get_level_values('map_id').isin(ids[sel])
                if mask.any():
                    ix = common[mask]
                    wins = {k:x.loc[ix,'win'].astype(int) for k,x in query.items()}
                    for left,right in [('multi','single'),('multi','matched'),('single','matched')]:
                        if right in wins:
                            dx = wins[left]-wins[right]
                            measure(dict(kind='slot_'+left+'-'+right,width=0,group=group),
                                    ix.get_level_values(0),dict(left_only=dx>0,right_only=dx<0,net=dx))
        source = {teacher:by_map(p,meta.index) for teacher,p in m.groupby('teacher')}
        add('source', source)
        for teacher,one in source.items():
            measure(dict(kind='teacher',width=0,group=teacher),meta.index,dict(
                unique=(one.wins>0)&one.wins.eq(programs['multi'].wins),
                winning_samples=one.wins,hand_samples=one.hand_wins))
        # Deduplicate repeated durations at the same pre-intervention state.
        good = m[m.win].drop_duplicates(['map_id','start','teacher'])
        both = good.merge(good,on=ID+['start'],suffixes=('','_b'))
        both = both[both.teacher<both.teacher_b].copy()
        if len(both):
            metrics = {}
            for k in ('a0','s0'):
                x,y = both[k],both[k+'_b']
                metrics[k+'_gap'] = abs(x-y)
                metrics[k+'_opposite'] = x*y<0
                metrics[k+'_opposite_025'] = (x*y<0)&(abs(x)>=.25)&(abs(y)>=.25)
            measure(dict(kind='conflict',width=0,group='different_teacher'),both.map_id,metrics)
            both[ID+['start','teacher','teacher_b','a0','a0_b','s0','s0_b','h','h_b']].to_csv(
                path/'p0_conflicts.csv',index=False)
    pd.DataFrame(scores).to_csv(path/'p0_coverage.csv',index=False)
    pd.DataFrame(pairs).to_csv(path/'p0_pairs.csv',index=False)
    print(path.name,'failed',len(meta),'covered',{k:int(x.covered.sum()) for k,x in programs.items()})
    return bundles


def profile(w):
    # Weights have unit mean within a segment, so CV is comparable across lengths.
    w = w/w.mean()
    return dict(constant=int(np.ptp(w)<1e-12),cv=w.std(),ess_frac=1/np.mean(w**2))


def segments(path,stats):
    p = read(path/'prefix.csv').sort_values(['map_id','k'])
    w = read(path/'windows.csv').sort_values(['map_id','width','a'])
    keys = META+['teacher','start','T']
    seg = p[keys].drop_duplicates()
    assert not seg.map_id.duplicated().any()
    assert len(w.merge(seg,on=keys))==len(w) and (w.tt==0).all()
    # Missing scans would silently change the denominator or bias the gate.
    assert all(set(w.loc[w.width==width,'map_id'])==set(seg.map_id) for width in [3,5])
    chosen = read(path/'chosen.csv')
    assert len(chosen)==len(seg)==len(chosen.merge(seg,on=keys))
    rows = []
    for mid,f in p.groupby('map_id'):
        data = dict(f.iloc[0][keys])
        T = int(data['T'])
        assert np.array_equal(f.k,np.arange(T+1)) and f.y.iloc[0]==data['orig'] and f.y.iloc[-1]==0
        y = f.y.to_numpy()
        z = (y==0).astype(int)
        k = np.flatnonzero(z)
        hand = np.flatnonzero(z & f.hand.to_numpy().astype(int))
        c = np.diff(z)
        credit = dict(first=k[0],last=k[-1],first_hand=hand[0] if len(hand) else np.nan,
                  last_hand=hand[-1] if len(hand) else np.nan,has_hand=bool(len(hand)),
                  completes=not bool(f.hand.iloc[-1]),changes=np.count_nonzero(c),
                  multi_flip=np.count_nonzero(c)>1,positive=(c>0).sum(),negative=(c<0).sum(),
                  zero=(c==0).sum(),nonzero_frac=(c!=0).mean(),variance=c.var(),
                  first_frac=k[0]/T,first_third_empty=not c[:max(1,T//3)].any(),
                  allzero=not c.any(),**profile(np.clip(1.+c,0,None)))
        for n in (1,3,6,10,15,20,30,40):
            credit['hand_by_'+str(n)] = (hand<=n).any()
            credit['wins_by_'+str(n)] = k[0]<=n
            credit['at_'+str(n)] = z[n] if n<=T else np.nan
        data.update(credit)
        rows.append(data)
    seg = pd.DataFrame(rows).set_index('map_id')
    p['success'] = p.y.eq(0).astype(int)
    p['delta'] = p.groupby('map_id').success.diff()
    pref = p[p.k>0]
    lookup = p.set_index(['map_id','k'])
    for field,col in [('aa','a'),('ta','b')]:
        ix = pd.MultiIndex.from_arrays([w.map_id,w[col]])
        assert np.array_equal(lookup.loc[ix,'y'],w[field])
        assert np.array_equal(lookup.loc[ix,'end'],w[field+'_end'])
    w['ct'] = 1-w['at'].eq(0).astype(int)
    w['ca'] = w.ta.eq(0).astype(int)-w.aa.eq(0).astype(int)
    w['interaction'] = w.ct-w.ca
    assert (w.loc[w.b==w['T'],'interaction']==0).all()
    w['before_first'] = w.b<w.map_id.map(seg['first'])
    w['prep'] = (w.ct>0)&w.before_first
    per = []
    for (mid,width),f in w.groupby(['map_id','width']):
        T = int(f['T'].iloc[0])
        assert np.array_equal(f.a,np.arange(max(1,T-width+1))) and np.array_equal(f.b,np.minimum(f.a+width,T))
        ct = f.ct.to_numpy()
        total,cover = np.zeros(T),np.zeros(T)
        c = lookup.loc[mid].delta.to_numpy()[1:]
        assert np.isfinite(c).all()
        nonzero = np.r_[0,np.cumsum(c!=0)]
        w.loc[f.index,'no_delta'] = (nonzero[f.b]==nonzero[f.a]).astype(int)
        for a,b,x in zip(f.a,f.b,ct):
            total[a:b] += x
            cover[a:b] += 1
        weight = total/cover
        row = dict(map_id=mid,width=width,nwin=len(ct),positive_windows=ct.sum(),
                   allzero=not ct.any(),allone=ct.all(),raw_constant=not np.ptp(ct),
                   variance=ct.var(),prep=f.prep.any(),prefix_missed=bool(((total>0)&(c==0)).any()),
                   covered_frames=(total>0).sum(),missed_frames=((total>0)&(c==0)).sum(),
                   early_frames=((total>0)&(np.arange(T)<seg.loc[mid,'first']-1)).sum(),
                   prefix_only=((total==0)&(c!=0)).sum(),
                   joint=((total>0)&(c!=0)).sum(),
                   extra_frac=(total>0).mean()-(c!=0).mean(),
                   frac_frames=(total>0).mean(),nonconstant=bool(np.ptp(weight)>1e-12),
                   **profile(1.+weight))
        per.append(row)
    params = pd.DataFrame(per)
    assert (w.loc[w.prep,'no_delta']==1).all()
    for width,q in params.groupby('width'):
        seg = seg.join(q.set_index('map_id').drop(columns='width').add_prefix(f'w{width}_'))
    seg.to_csv(path/'p0_segments.csv')
    print(path.name,'segments',len(seg),'nonconstant',
          params.groupby('width').nonconstant.sum().to_dict(),'teachers',seg.teacher.value_counts().to_dict())
    segment_summary(seg,pref,w,stats)
    return seg,pref,w


def segment_summary(seg,pref,w,stats):
    keys = META+['teacher','start','T']
    for group,sel in groups(seg).items():
        m = seg.loc[sel]
        attrs = {k:m[k] for k in m.columns if k not in keys}
        attrs['constant'] = m.constant.astype(bool)
        summary(stats,dict(kind='segment',width=0,group=group),m.index,attrs)
    for group,sel in groups(pref).items():
        a = pref.loc[sel]
        summary(stats,dict(kind='prefix',width=0,group=group),a.map_id,dict(
            positive=a.delta>0,negative=a.delta<0,nonzero=a.delta!=0,
            hand_success=a.hand.eq(1)&a.y.eq(0),completed_success=a.hand.eq(0)&a.y.eq(0)))
    for width,x in w.groupby('width'):
        at = x['at']
        more = {**groups(x),**{p:x.phase.eq(p) for p in ['early','mid','late']},
                'speed_lt2.5':x.speed.abs()<2.5,'speed_2.5to10':x.speed.abs().between(2.5,10,inclusive='left'),
                'speed_ge10':x.speed.abs()>=10,'start_large':x.bearing_deg.abs()>=25,
                'start_small':x.bearing_deg.abs()<25,'local_large':x.bearing.abs()>=25,
                'local_small':x.bearing.abs()<25,'len1to6':x['T']<=6,'len7to15':x['T'].between(7,15),
                'len16to30':x['T'].between(16,30),'len31plus':x['T']>30,
                'before_first':x.before_first,'no_delta':x.no_delta.eq(1),
                'at_success':at.eq(0),'at_collision':at.eq(1),'at_offroad':at.eq(2),
                'at_incident':at.isin([1,2]),'at_timeout':at.eq(3)}
        if 'resume' in x:
            more.update(resumed=(x.resume==1)&(x.b<x['T']),ended_early=(x.resume==0)&(x.b<x['T']))
        for group,sel in more.items():
            a = x.loc[sel]
            summary(stats,dict(kind='window',width=width,group=group),a.map_id,dict(
                positive=a.ct>0,negative=a.ct<0,zero=a.ct==0,
                at_success=a['at'].eq(0),at_collision=a['at'].eq(1),at_offroad=a['at'].eq(2),
                at_timeout=a['at'].eq(3),at_incident=a['at'].isin([1,2]),
                prep=a.prep,positive_no_delta=(a.ct>0)&a.no_delta.eq(1),
                positive_no_net=(a.ct>0)&a.ca.eq(0),terminal=a.b==a['T']))
            # At b=T the two suffix policies coincide by construction.
            a = a[a.b<a['T']]
            t,c,inter = a.ct,a.ca,a.interaction
            summary(stats,dict(kind='interaction',width=width,group=group),a.map_id,dict(
                at_success=a['at'].eq(0),at_collision=a['at'].eq(1),at_offroad=a['at'].eq(2),
                at_timeout=a['at'].eq(3),prep=a.prep,positive_no_delta=(t>0)&a.no_delta.eq(1),
                both_positive=(t>0)&(c>0),teacher_only=(t>0)&(c==0),actor_only=(t==0)&(c>0),
                conflict=t*c<0,both_zero=(t==0)&(c==0),actor_negative_only=(t==0)&(c<0),
                ct=t,ca=c,ca_negative=c<0,nonzero=inter!=0,mean_I=inter,
                minus1=inter==-1,plus1=inter==1,plus2=inter==2))


def merged(data,signals,pooled):
    scores,pairs = [],[]
    for protocol in next(iter(data.values())):
        parts = {k:v[protocol] for k,v in data.items()}
        _,methods,full = next(iter(parts.values()))
        meta = pd.concat({k:a for k,(a,b,c) in parts.items()},names=['parent'])
        sets = {method:pd.concat({k:b[method] for k,(a,b,c) in parts.items()},names=['parent'])
                for method in methods}
        coverage(scores,pairs,protocol,sets,meta,full)
    pd.DataFrame(scores).to_csv(ROOT/'p0_merged_coverage.csv',index=False)
    pd.DataFrame(pairs).to_csv(ROOT/'p0_merged_pairs.csv',index=False)
    stats = []
    for labels,parts in pooled.items():
        x = pd.concat(parts)
        summary(stats,dict(labels),x.index,{k:x[k] for k in x})
    if len(signals)==len(data):
        seg,pref,w = [pd.concat(v,ignore_index=i!=0) for i,v in enumerate(zip(*signals))]
        pd.concat({k:s[0] for k,s in zip(data,signals)},names=['parent']).to_csv(
            ROOT/'p0_merged_segments.csv')
        segment_summary(seg,pref,w,stats)
    pd.DataFrame(stats).to_csv(ROOT/'p0_merged_signals.csv',index=False)


def main(names):
    # The timing pilot used only I909. Exclude these same map identities for
    # every parent, including those parents whose own failure order differs.
    screen = []
    first = ROOT/'I909/candidates.csv'
    if first.is_file():
        pilot = pd.read_csv(first,usecols=['map_id','idx']).drop_duplicates().sort_values('idx')
        screen = pilot.head(24).map_id.to_list()
    data,signals,pooled = {},[],{}
    for name in names:
        path = ROOT/name
        stats = []
        data[name] = candidates(path,stats,screen,pooled)
        if (path/'windows.csv').is_file():
            signals.append(segments(path,stats))
        pd.DataFrame(stats).to_csv(path/'p0_signals.csv',index=False)
    if set(data)=={'I909','I910','I911'}:
        merged(data,signals,pooled)


if __name__=='__main__':
    main(sys.argv[1:] or [n for n in ['I909','I910','I911'] if (ROOT/n/'candidates.csv').is_file()])
