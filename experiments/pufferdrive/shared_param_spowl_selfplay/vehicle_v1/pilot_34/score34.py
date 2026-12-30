"""Recompute all raw scores and paired effects, keeping unavailable observations missing."""
from pathlib import Path
from hashlib import sha256
import json,sys
import numpy as np,pandas as pd
J=Path('job');A=J/'comparison';D=J/'tables'
ID=['map_id','scenario_id','track_id','sdc']
def save(name,rows):
    f=D/f'{name}.csv';tmp=f.with_suffix('.csv.partial')
    pd.DataFrame(rows).to_csv(tmp,index=False,float_format='%.10g');tmp.replace(f)
def delta(x,y):
    gained=(x!=0)&(y==0);lost=(x==0)&(y!=0)
    inc=lambda v:np.isin(v,[1,2])
    return dict(gained=int(gained.sum()),lost=int(lost.sum()),net=int(gained.sum()-lost.sum()),
       kept=int(((x==0)&(y==0)).sum()),to_collision=int((lost&(y==1)).sum()),to_offroad=int((lost&(y==2)).sum()),
       to_timeout=int((lost&(y==3)).sum()),from_incident=int((gained&inc(x)).sum()),
       incident_net=int(inc(y).sum()-inc(x).sum()))
def arr(x):
    a,b,c,d=map(int,np.bincount(x,minlength=4))
    return dict(n=len(x),success=a,collision=b,offroad=c,incident=b+c,timeout=d,rate=100*a/max(len(x),1))
def summarize():
    h=np.load(A/'verified.npz',allow_pickle=False);ids=h['ids']
    ref=pd.MultiIndex.from_arrays([ids[:,0],h['scenarios'],ids[:,1],ids[:,2]],names=ID)
    hist=pd.read_csv(A/'history.csv').set_index(['arm','step'])
    geom=pd.read_csv(A/'geometry.csv').set_index(['map_id','track_id']).loc[ref.droplevel([1,3])]
    assert len(ref)==4861 and np.unique(ids[:,0]).size==768
    _,mid=np.unique(ids[:,0],return_inverse=True)
    W=np.random.default_rng(340001).multinomial(768,np.full(768,1/768),size=5000).astype(float)
    den=W@np.bincount(mid)
    def ci(diff):return np.quantile((W@np.bincount(mid,weights=diff))/den,[.025,.975])*100
    scores=[];paired=[];groups=[];flow=[];impulse=[];ablation=[];out={};starts={};intro=[];retain=[]
    for f in sorted((J/'eval_all').glob('*.json'),key=lambda p:int(p.stem)):
        r=json.loads(f.read_text());k=int(r['k']);csv=f.with_suffix('.csv')
        assert r['version']=='raw' and r['split']=='dev' and r['seed']==20261119 and r['csv']==sha256(csv.read_bytes()).hexdigest()
        x=pd.read_csv(csv,dtype={'scenario_id':str}).set_index(ID)
        assert x.index.is_unique and len(x)==4861 and ref.isin(x.index).all()
        x=x.loc[ref];y=x.y.to_numpy('i1');out[k]=y
        for n,v in arr(y).items():
            if n in r:assert abs(v-r[n])<1e-6
        starts[k]=x.mu0.to_numpy()
        scores.append(dict(step=k,**arr(y),actor=r['actor'],sat_long=r['sat_long'],sat_turn=r['sat_turn'],
                     steer_change10=r['steer_change10'],mu0_median=np.median(x.mu0),acc0_mean=x.acc0.mean(),acc0_positive=(x.acc0>0).sum()))
        for tag,mask in [('bearing_abs_ge20',x.bearing_deg.abs()>=20),('bearing_abs_lt5',x.bearing_deg.abs()<5),
          ('range_ge80',x.initial_distance>=80),('range_lt15',x.initial_distance<15),('speed_lt2',x.speed0.abs()<2),
          ('closing_3s_5m',geom.closing>0),('not_closing',geom.closing==0),('sdc',ids[:,2]==1),('peer',ids[:,2]==0)]:
            groups.append(dict(step=k,group=tag,**arr(y[np.asarray(mask)])))
        for a in [29,31,32,33]:
            q=dict(step=k,reference=a,available=(a,k) in hist.index,paired=False)
            if q['available']:
                u=hist.loc[a,k]
                q.update(ref_success=u.success,ref_incident=u.collision+u.offroad,ref_timeout=u.timeout,
                   net=int((y==0).sum()-u.success),incident_net=int(np.isin(y,[1,2]).sum()-u.collision-u.offroad))
                if u.per_car:
                    b=h[f'{a}_{k}'];q.update(paired=True,**delta(b,y))
                    q['lo_pp'],q['hi_pp']=ci((y==0)*1-(b==0))
                    q['inc_lo_pp'],q['inc_hi_pp']=ci(np.isin(y,[1,2])*1-np.isin(b,[1,2]))
            paired.append(q)
        extra=J/f'diagnosis/check_{k}.json'
        if extra.is_file():
            v=json.loads(extra.read_text());assert v['actor']==r['actor']
            impulse.extend(v['impulse'])
            if k%10000==0:
                mat=np.asarray(json.loads((J/f'diagnosis/K_{k}.json').read_text())['rows'])
                for i,mode in enumerate(['raw','no_K','no_shared']):
                    ablation.append(dict(step=k,mode=mode,**arr(mat[:,i+2]),**delta(mat[:,2],mat[:,i+2])))
    if not out:return
    grid=list(out);ys=np.stack(list(out.values()))
    np.savez_compressed(D/'car_outcomes.npz',ids=ids,scenarios=h['scenarios'],step=grid,y=ys,mu0=np.stack(list(starts.values())))
    for gap in (1000,10000):
        ever=np.zeros(4861,bool);prev=np.zeros_like(ever)
        for k,y in out.items():
            if k%gap:continue
            b=out.get(k-gap)
            if b is not None:
                x,v=starts[k-gap],starts[k];g=(y==0)&(b!=0)
                fn=(x>0)&(v<=0);fp=(x<=0)&(v>0)
                row=dict(step=k,gap=gap,first_seen=int((g&~ever).sum()),recovered=int((g&ever).sum()),
                    lost_immediately=int((prev&(y!=0)).sum()),lost_immediately_inc=int((prev&np.isin(y,[1,2])).sum()),
                    pos_to_neg=fn.sum(),neg_to_pos=fp.sum(),median_drift=np.median(v-x),**delta(b,y))
                row['lo_pp'],row['hi_pp']=ci((y==0)*1-(b==0));flow.append(row)
                prev=g&~ever
            ever|=y==0
    for j,k in enumerate(grid):
        if k-1000 not in out:continue
        gain=(out[k]==0)&(out[k-1000]!=0)
        for name,q in [('gained',gain),('previous',out[k]==0)]:
            for gap in (1000,3000,10000,30000):
                if k+gap not in out:continue
                future=[out[v] for v in range(k+1000,k+gap+1,1000) if v in out]
                if len(future)!=gap//1000:continue
                retain.append(dict(step=k,cohort=name,gap=gap,n=q.sum(),at_gap=(q&(future[-1]==0)).sum(),
                     continuous=(q&np.logical_and.reduce([v==0 for v in future])).sum(),incident=(q&np.isin(future[-1],[1,2])).sum()))
    if set(range(30000,40001,1000))<=set(grid):
        fixed=h['fixed'];own=(out[30000]==0)&(out[31000]==0);rows=[]
        for name,cohort,arms in [('historic4',fixed,[29,31,32,33,34]),('common5',fixed&own,[29,31,32,33,34]),('own',own,[34])]:
            for a in arms:
                read=lambda k:out[k] if a==34 else h[f'{a}_{k}']
                start=(read(30000)==0)&(read(31000)==0)
                later=np.stack([read(k) for k in range(32000,40001,1000)])
                stable=(later==0).all(0);inc=np.isin(later,[1,2]).any(0)
                rows.append(dict(cohort=name,arm=a,n=cohort.sum(),covered=(cohort&start).sum(),pass9=(cohort&stable).sum(),
                     pass11=(cohort&start&stable).sum(),any_incident=(cohort&inc).sum(),last_pass=(cohort&(later[-1]==0)).sum()))
        save('fixed_cohorts',rows)
    for name,data in [('raw_scores',scores),('same_age',paired),('subgroups',groups),('traffic_flow',flow),('retention',retain),
                      ('steering_probe',impulse),('diagnostic_K',ablation)]:
        if data:save(name,data)
    print('SCORES VERIFIED',len(grid),scores[-1])
if __name__=='__main__':summarize()
