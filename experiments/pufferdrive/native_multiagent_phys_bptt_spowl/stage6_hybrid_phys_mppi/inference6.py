"""Preregistered development decision and confirmatory family."""
import numpy as np
from study import *

PROTOCOL=read(OUT/'configs/selection_and_confirmation.json')
OBJ=tuple(PROTOCOL['objectives']['higher']+PROTOCOL['objectives']['lower'])
SIGN={k:(1 if k in PROTOCOL['objectives']['higher'] else -1) for k in OBJ}
ORDER=('D','B','C','D_pure')

def weights_for(meta,ids):
    mapping={(r['scenario_id'],r['target_track_id']):r['map_id'] for r in meta}
    _,inv,counts=np.unique([mapping[k] for k in ids],return_inverse=True,return_counts=True)
    m=len(counts)
    draws=np.random.default_rng(SEED).multinomial(m,np.full(m,1/m),size=20000)
    w=draws[:,inv]/(draws@counts)[:,None]
    return w,dict(pairs=len(ids),maps=m,unit='map_cluster' if m<len(ids) else 'paired_scene')

def compare(w,delta,keys):
    draws=w@delta;est=delta.mean(0);bounds=np.percentile(draws,[2.5,97.5],axis=0)
    return {k:dict(delta=float(est[j]),lo=float(bounds[0,j]),hi=float(bounds[1,j])) for j,k in enumerate(keys)}

def decision(by,rows,meta):
    ids=sorted(next(iter(by.values())))
    w,unit=weights_for(meta,ids)
    def arr(k,m,h):return np.array([[by[tag(k,m,h)][i][f] for f in OBJ] for i in ids],float)
    arms0={f'{k}_H{h}':{m:arr(k,m,h) for m in MODES} for k in ('P0','P1') for h in [3,5]}
    arms0['pooled']={m:np.mean([a[m] for a in arms0.values()],axis=0) for m in MODES}
    result={};pairs=[]
    for label,mat in arms0.items():
        means={m:a.mean(0) for m,a in mat.items()}
        sign=np.array([SIGN[k] for k in OBJ])
        dominated={m:[n for n in MODES if n!=m and np.all((means[n]-means[m])*sign>=0) and np.any((means[n]-means[m])*sign>0)] for m in MODES}
        comp={}
        for j,n in enumerate(MODES):
            for m in MODES[j+1:]:
                stats=compare(w,mat[m]-mat[n],OBJ)
                comp[m+'-'+n]=stats
                pairs.extend(dict(scope=label,candidate=m,reference=n,metric=k,**v) for k,v in stats.items())
        result[label]=dict(dominated_by=dominated,front=[m for m in MODES if not dominated[m]],metrics={m:dict(zip(OBJ,map(float,v))) for m,v in means.items()},pairs=comp)
    pooled=result['pooled'];margins=PROTOCOL['noninferiority']['margins']
    qualifiers={}
    for m in ORDER:
        dif=pooled['pairs'][m+'-A']
        guards={k:dict(point_ok=v['delta']*SIGN[k]>=0,noninferior=(v['lo'] if SIGN[k]==1 else -v['hi'])>=-margins[k]) for k,v in dif.items() if k in margins}
        qualifiers[m]=dict(pareto=m in pooled['front'],safe_improvement=dif['safe_success']['lo']>0,guards=guards)
        qualifiers[m]['qualified']=qualifiers[m]['pareto'] and qualifiers[m]['safe_improvement'] and all(all(s.values()) for s in guards.values())
    def priority(m):
        dif=pooled['pairs'][m+'-A']
        return (-dif['safe_success']['lo'],-dif['safe_success']['delta'],dif['collision_rate']['delta'],dif['offroad_rate']['delta'],dif['episode_cost']['delta'])
    eligible=[m for m in ORDER if qualifiers[m]['qualified']]
    best=min(eligible,key=priority) if eligible else 'D'
    tests={}
    for k,m,h in arms(8,True):
        name=f'{k}-{m} H8 - H5';d={r['metric']:r for r in rows if r['contrast']==name}
        tests[name]=d['safe_success']['lo']>0 and d['success']['delta']>=0 and d['average_speed']['delta']>=0
    write(OUT/'results/development_pareto.json',dict(design=unit,groups=result,qualifications=qualifiers))
    csvout(OUT/'results/development_all_formula_pairs.csv',pairs)
    path=OUT/'configs/frozen_best.json'
    if path.exists():raise FileExistsError('Best already frozen')
    write(path,dict(best=best,fallback=not eligible,dev_pairs=len(ids),front=pooled['front'],qualifications=qualifiers,confirm_horizons=[3,5]+([8] if any(tests.values()) else []),h8_tests=tests,protocol='configs/selection_and_confirmation.json'))

def confirm(rows,by,meta,best):
    ids=sorted(next(iter(by.values())))
    w,unit=weights_for(meta,ids);tests=[]
    def scores(model,mode,h,metric):return np.array([by[tag(model,mode,h)][i][metric] for i in ids],dtype=float)
    for h in (3,5):
        for hyp in PROTOCOL['confirmation_family']['hypotheses']:
            raw=hyp['contrast'];k=hyp['metric']
            if raw.startswith('interaction'):
                d=(scores('P1',best,h,k)-scores('P1','A',h,k))-(scores('P0',best,h,k)-scores('P0','A',h,k))
                name='interaction '+best
            elif raw.endswith('implicit'):
                d=scores('P1','A',h,k)-scores('implicit','A',h,k);name=raw
            else:d=scores('P1',best,h,k)-scores('P1','A',h,k);name=f'P1-{best} - P1-A'
            sign=-1 if hyp['improvement']=='decrease' else 1
            obs=sign*d.mean();centered=sign*(d-d.mean())
            pv=(1+int(np.count_nonzero(w@centered>=obs-1e-14)))/(len(w)+1)
            match,=[r for r in rows if (r['h'],r['contrast'],r['metric'],r['scope'])==(h,name,k,'all')]
            tests.append(dict(**match,positive_direction=hyp['improvement'],one_sided_p=pv))
    last=0.
    for i,r in enumerate(sorted(tests,key=lambda r:r['one_sided_p'])):
        last=max(last,min(1.,(len(tests)-i)*r['one_sided_p']));r['holm_p']=last;r['holm_reject']=last<=.05
    assert len(tests)==8
    csvout(OUT/'results/confirm_primary_holm.csv',tests)
    write(OUT/'results/confirm_primary_holm.json',dict(unit=unit,family=PROTOCOL['confirmation_family'],tests=tests))

