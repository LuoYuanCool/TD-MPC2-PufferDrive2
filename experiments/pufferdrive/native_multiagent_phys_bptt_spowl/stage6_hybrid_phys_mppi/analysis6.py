"""Scene-keyed native outcomes, candidate telemetry and prespecified selection."""
from itertools import product
import argparse
import numpy as np
from study import *
from inference6 import weights_for, decision, confirm

def rid(r):return (r['scenario_id'],int(r['target_track_id']))
def previous():
    pairs=[];sampling={}
    for h in [3,5]:
        groups={}
        for k in ['P0','P1','implicit']:
            from_files=[r for file in sorted((PRE/'data'/f'pre_{k}_h{h}').glob('*.json')) for r in read(file)]
            groups[k]={rid(r):r for r in from_files}
            assert len(from_files)==len(groups[k])==256
        for scope in ('all','outside'):
            ids=sorted(j for j,r in groups['P0'].items() if scope=='all' or r['start_goal_distance']>=2)
            assert len(ids)==(256 if scope=='all' else 224)
            assert all(sorted(j for j,r in rows.items() if scope=='all' or r['start_goal_distance']>=2)==ids for rows in groups.values())
            assert all(len({groups[g][key]["map_id"] for g in groups})==1 for key in ids)
            weights,sampling[scope]=weights_for(list(groups["P0"].values()),ids)
            for i,j in [('P0','implicit'),('P1','implicit'),('P1','P0')]:
                diff=np.array([[float(groups[i][p][k])-float(groups[j][p][k]) for k in KEYS[:7]] for p in ids])
                pairs+=paired(weights,diff,f'{i} - {j}',h,scope,KEYS[:7])
    csvout(OUT/'results/stage5_pairs.csv',pairs)
    write(OUT/'results/stage5_pairs.json',dict(n_draws=20000,sampling=sampling,rows=pairs))
def draws(n):
    return np.random.default_rng(SEED).multinomial(n,np.full(n,1/n),size=20000).astype('f8')/n
def paired(w,diff,name,h,scope,metrics=KEYS):
    bounds=np.percentile(w@diff,[2.5,97.5],axis=0).T
    return [dict(scope=scope,n=len(diff),h=h,contrast=name,metric=k,delta=float(m),lo=float(l),hi=float(u)) for k,m,(l,u) in zip(metrics,diff.mean(0),bounds,strict=True)]

def qhist(counts,q):
    bits=np.arange(65536,dtype=np.uint16)
    vals=bits.view(np.float16).astype(float);ok=counts>0
    v=vals[ok];cnt=counts[ok];order=np.argsort(v);v=v[order];acc=cnt[order].cumsum()
    rank=(acc[-1]-1)*q;lo=int(np.floor(rank));hi=int(np.ceil(rank))
    vl,vh=v[np.searchsorted(acc,[lo+1,hi+1])]
    return float(vl+(vh-vl)*(rank-lo))

def telemetry(folder,h,kind,rr):
    if kind=='actor':return None
    arrays=[]
    for f in sorted(folder.glob('*.npz')):
        with np.load(f) as d:arrays.append((d['steps'],d['totals'],d['hist']))
    steps,totals,hist=[np.stack(columns).sum(0) for columns in zip(*arrays)]
    n=totals[0]
    def stepstats(s):
        assert s[0]>0
        keys=('cn','rv','re','vehicle_gt_cn','edge_gt_cn','any_gt_cn')
        return dict(alive_candidate_steps=int(s[0]),**{k:float(v/s[0]) if k=='cn' or kind!='implicit' else None for k,v in zip(keys,s[1:])})
    dest=dict(by_step=[stepstats(s) for s in steps],pooled=stepstats(steps.sum(0)),candidates=int(n))
    for i,k in enumerate(('window','terminal')):
        assert hist[i].sum()==n
        dest[k]=dict(mean=float(totals[1+i]/n),p50=qhist(hist[i],.5),p90=qhist(hist[i],.9))
    for i,k in enumerate(('risk_gt_0.1','risk_gt_cn')):
        dest[k]=dict(mean_longest_streak=float(totals[3+i]/n),mean_positive_streak=float(totals[7+i]/totals[5+i]) if totals[5+i]>0 else None) if kind!='implicit' else None
    weights=[r['episode_length'] for r in rr]
    for k in ('ap_eligible','ap_any','adm_accept','fallback'):
        dest[k]=float(np.average([r[k] for r in rr],weights=weights))
    return dest

def contrasts(h,phase,best):
    def T(k,m):return tag(k,m,h)
    combos=[]
    def sub(name,a,b):combos.append((name,[(1,a),(-1,b)]))
    for k in ('P0','P1'):
        sub(k+'-A - implicit',T(k,'A'),T('implicit','A'))
        choices=('B','C','D','D_pure') if phase=='dev' and h!=8 else ('D',) if phase=='dev' else (best,)
        for m in choices:
            sub(f'{k}-{m} - {k}-A',T(k,m),T(k,'A'))
    for m in ('A',*choices):
        sub('P1 - P0 / '+m,T('P1',m),T('P0',m))
    for m in (('D','B') if phase=='dev' and h!=8 else ('D',) if phase=='dev' else (best,)):
        combos.append(('interaction '+m,[(1,T('P1',m)),(-1,T('P1','A')),(-1,T('P0',m)),(1,T('P0','A'))]))
    if phase!='dev':sub(f'P1-{best} - implicit',T('P1',best),T('implicit','A'))
    return combos

def analyze(phase):
    models={};rows=[];all_by={};tm={};data=[]
    meta=group_list(phase);ids=sorted(map(rid,meta));assert len(set(ids))==len(ids)
    scopes={'all':ids}
    if phase=='history':scopes['outside']=sorted(rid(r) for r in meta if r['start_goal_distance']>=2);assert len(scopes['outside'])==224
    tasks0=tasks(phase)
    for k,m,h in tasks0:
        t=tag(k,m,h);folder=OUT/'blocks'/phase/t
        rr=[r for f in sorted(folder.glob('*.json')) for r in read(f)]
        assert sorted(map(rid,rr))==ids,(phase,t,len(rr),len(ids))
        all_by[t]={rid(r):r for r in rr}
        models[t]={}
        for scope,scope_ids in scopes.items():
            d=[all_by[t][i] for i in scope_ids]
            models[t][scope]={f:float(np.mean([r[f] for r in d])) for f in KEYS}
            for f in ('slow_frac','stopped_frac','actor_l2'):
                models[t][scope][f+'_scene_mean']=models[t][scope][f]
                models[t][scope][f]=float(np.average([r[f] for r in d],weights=[r['episode_length'] for r in d]))
            models[t][scope]['goal_count']=sum(r['success'] for r in d);models[t][scope]['safe_count']=sum(r['safe_success'] for r in d);models[t][scope]['n']=len(d)
        tm[t]=telemetry(folder,h,k,rr)
        for r in rr:data.append(dict(policy=t,**r))
    best=read(OUT/'configs/frozen_best.json')['best'] if phase!='dev' else None
    sampling={}
    for scope,indices in scopes.items():
        w,sampling[scope]=weights_for(meta,indices);array={t:np.array([[vals[i][k] for k in KEYS] for i in indices],float) for t,vals in all_by.items()}
        ratio_keys=('slow_frac','stopped_frac','actor_l2')
        boot_ratios={}
        for name,values in all_by.items():
            length=np.asarray([values[i]['episode_length'] for i in indices],float)
            numer=np.array([[values[i][key] for key in ratio_keys] for i in indices])*length[:,None]
            boot_ratios[name]=(w@numer)/(w@length)[:,None]
        def contrast_rows(terms,name,h):
            diff=sum(coef*array[t] for coef,t in terms)
            result=paired(w,diff,name,h,scope)
            bounds=np.percentile(sum(coef*boot_ratios[t] for coef,t in terms),[2.5,97.5],axis=0)
            for row in result:
                k=row['metric']
                if k in ratio_keys:
                    j=ratio_keys.index(k)
                    row.update(delta=sum(coef*models[t][scope][k] for coef,t in terms),lo=float(bounds[0,j]),hi=float(bounds[1,j]))
            return result
        for h in sorted({h for k,m,h in tasks0}):
            for name,terms in contrasts(h,phase,best):
                rows+=contrast_rows(terms,name,h)
        if phase=='dev':
            for k,m,h in arms(8,True):
                rows+=contrast_rows([(1,tag(k,m,8)),(-1,tag(k,m,5))],f'{k}-{m} H8 - H5',8)
    csvout(OUT/f'results/{phase}_per_scene.csv',data)
    csvout(OUT/f'results/{phase}_pairs.csv',rows)
    csvout(OUT/f'results/{phase}_models.csv',[dict(policy=k,scope=s,**v) for k,sc in models.items() for s,v in sc.items()])
    write(OUT/f'results/{phase}_summary.json',dict(models=models,telemetry=tm,paired=rows,replicates=20000,sampling=sampling))
    if phase=='dev':decision(all_by,rows,meta)
    if phase=='confirm':confirm(rows,all_by,meta,best)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase');a=p.parse_args()
    if a.phase=='previous':previous()
    else:analyze(a.phase)

