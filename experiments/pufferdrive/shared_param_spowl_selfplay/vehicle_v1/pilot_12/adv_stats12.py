"""Scene-paired analysis of the two-by-two fixed 350K policy improvement test."""
import csv
from pathlib import Path
import numpy as np
from measure12 import save,base

dst=base/'advantage'
p10=Path(__file__).resolve().parent.parent/'pilot_10_retention'


def read(path):
    with path.open() as f:return list(csv.DictReader(f))


def key(r):
    return r['scenario_id'],int(r['track_id']),int(r['map_id'])


def compare(split):
    ref=read(p10/split/'angles.csv') if split!='dev' else read(base/'geometry.csv')
    ids=list(map(key,ref))
    assert len(ids)==len(set(ids))
    out=[{k:r[k] for k in ('map_id','track_id','scenario_id','initial_distance','bearing_deg')} for r in ref]
    def load(path,kind):
        v={key(r):int(r['outcome']) for r in read(path)}
        assert set(v)==set(ids)
        y=np.array([v[i] for i in ids])
        for r,j in zip(out,y):r[kind]=j
        return y
    old=load(dst/'base_dev.csv' if split=='dev' else p10/split/'A.csv','parent')
    if split=='dev':np.testing.assert_array_equal(old,load(dst/'projected/base_dev.csv','verify'))
    arms={}
    for named,folder in [('dpg',dst),('proj',dst/'projected')]:
        for kind in ('absolute','relative'):
            group=named+'_'+kind
            arms[group]=np.stack([load(folder/f'{kind}_{s}_{split}.csv',group+'_'+str(s)) for s in (909,910,911)])
    save(dst/f'paired_{split}.csv',out)
    dist=np.array([float(r['initial_distance']) for r in ref])
    large=np.array([abs(float(r['bearing_deg']))>=25 for r in ref])
    masks={'all':dist>=0,'near_large':(dist<30)&large,'short_large':(dist<100)&large,
           'short_small':(dist<100)&~large,'long':dist>=100}
    rows=[]
    print(split,'parent',np.bincount(old,minlength=4))
    for name,mask in masks.items():
        rng=np.random.default_rng(20261119)
        width=mask.sum()
        a,b,c,d=[(v[:,mask]==0).astype(float) for v in arms.values()]
        parent=(old[mask]==0)
        diffs={k:x-parent for k,x in zip(arms,(a,b,c,d))}
        diffs.update(update_effect=(c+d-a-b)/2,relative_effect=(b+d-a-c)/2,interaction=d-b-c+a)
        diffs.update(relative_when_projected=d-c,project_when_relative=d-b)
        mean=np.stack([v.mean(0) for v in diffs.values()],-1)
        sample=[]
        for _ in range(100):
            draws=rng.integers(width,size=(200,width))
            sample.append(100*mean[draws].mean(1))
        lower,upper=np.percentile(np.concatenate(sample),[2.5,97.5],axis=0)
        for j,(group,v) in enumerate(diffs.items()):
            record=dict(split=split,subset=name,scenes=width,group=group,change_pp=v.mean()*100,lo=lower[j],hi=upper[j],
                        original=sum(parent),s909='',s910='',s911='',collision='',offroad='',timeout='',gain='',loss='')
            if group in arms:
                m=arms[group][:,mask]
                safe=(m==0).sum(1)
                record.update(s909=safe[0],s910=safe[1],s911=safe[2],collision=(m==1).sum(),offroad=(m==2).sum(),
                              timeout=(m==3).sum(),gain=(v>0).sum(),loss=(v<0).sum())
            if name=='all':print(group,*[round(w,3) for w in [record['change_pp'],lower[j],upper[j]]],record['s909'],record['s910'],record['s911'])
            rows.append(record)
    return rows


if __name__=='__main__':
    save(dst/'outcomes.csv',[r for split in ('dev','holdout','replication') for r in compare(split)])
