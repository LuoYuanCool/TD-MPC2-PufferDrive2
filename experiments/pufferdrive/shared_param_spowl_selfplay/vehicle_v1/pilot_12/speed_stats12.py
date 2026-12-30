"""Summarize matched speed visibility, bootstrapping unique scenes."""
from pathlib import Path
import csv
import numpy as np
from measure12 import base,save

folder=base/'speed'


def table(path):
    with path.open() as f:return list(csv.DictReader(f))


def summary(split):
    suffix='' if split=='dev' else '_'+split
    data=[table(folder/f'I{s}{suffix}.csv') for s in (909,910,911)]
    ids=[[tuple(r[k] for k in ['map_id','scenario_id','track_id']) for r in d] for d in data]
    assert ids[0]==ids[1]==ids[2] and len(set(ids[0]))==len(ids[0])
    def get(k):return np.array([[int(r[k]) for r in d] for d in data])
    ref=get('native')
    initial=get('moving_initial')
    assert (initial[0]==initial).all()
    print(split,'maps with moving',sum(initial[0]>0),'out of',len(ids[0]))
    if split=='dev':
        for k in ['continuous','falsezero','mismatch','moving_reentry','again_comparable','again_forward']:
            print(k,get(k).sum())
        for k in ['delta_accel','delta_steer']:
            u=np.abs([float(r[k]) for d in data for r in d])
            print(k,'mean absolute',u.mean(),'over 0.1',int((u>.1).sum()))
    rows=[]
    pool=table(base/'segments'/('paired_'+split+'.csv')) if split in ('replication','holdout') else None
    mask={'all':np.ones(len(ids[0]),bool),'all_failed':(ref!=0).all(0),'all_succeeded':(ref==0).all(0)}
    if pool:
        assert [r['scenario_id'] for r in pool]==[r[1] for r in ids[0]]
        near=np.array([float(r['initial_distance'])<30 and abs(float(r['bearing_deg']))>=25 for r in pool])
        mask.update(near_large=near,near_large_failed=near&mask['all_failed'])
    for mode in (['first','onset','zero'] if split=='dev' else ['first']):
        new=get(mode)
        for sub,m in mask.items():
            a,b=ref[:,m],new[:,m]
            z=(b==0).astype(int)-(a==0)
            mean=z.mean(0)*100
            rng=np.random.default_rng(20261119)
            samples=np.concatenate([mean[rng.integers(len(mean),size=(200,len(mean)))].mean(1) for _ in range(100)])
            lo,hi=np.percentile(samples,[2.5,97.5])
            changes=(np.bincount(b.flatten(),minlength=4)-np.bincount(a.flatten(),minlength=4)).tolist()
            row=dict(split=split,mode=mode,subset=sub,scenes=int(m.sum()),moving_seen=int(sum(initial[0,m]>0)),
                     native_safe=int((a==0).sum()),new_safe=int((b==0).sum()),new909=int(sum(b[0]==0)),
                     new910=int(sum(b[1]==0)),new911=int(sum(b[2]==0)),gain=int((z>0).sum()),loss=int((z<0).sum()),
                     recovered_maps=int((z>0).any(0).sum()),lost_maps=int((z<0).any(0).sum()),
                     d_collision=changes[1],d_road=changes[2],d_timeout=changes[3],pp=mean.mean(),lo=lo,hi=hi)
            rows.append(row)
            if sub in ('all','all_failed','near_large_failed'):
                print(mode,sub,m.sum(),row['moving_seen'],'gain/loss',row['gain'],row['loss'],'unique',row['recovered_maps'],row['lost_maps'],'by_seed',z.sum(1),changes,'pp',np.round([mean.mean(),lo,hi],3))
    return rows


if __name__=='__main__':
    save(folder/'summary.csv',[v for split in ('dev','test','replication','holdout') for v in summary(split)])
