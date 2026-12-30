"""Per-scene kinematics, read only after all collection. No policy or environment imports.

Yaw progress uses the realized path up to the first outcome. Its 10/90 percent
points describe motion retrospectively, not road geometry or the desired turn.
All speeds come from pre-action ticks, never the terminal velocity reset.
"""
import csv
from pathlib import Path
import numpy as np
import torch

OUT = Path(__file__).resolve().parent/'correction'


def longest(mask):
    edges = np.flatnonzero(np.diff(np.r_[False,mask,False]))
    return int((edges[1::2]-edges[::2]).max(initial=0))


def measures(motion,a):
    n = len(a)
    xy = motion[:,:2]
    v = motion[:-1,2]
    yaw = np.rad2deg(np.diff(motion[:,3]))
    arc = np.abs(yaw).cumsum()
    u,s = a.T
    h = min(6,n)
    d = dict(path_m=np.linalg.norm(np.diff(xy,axis=0),axis=1).sum(),
             net_m=np.linalg.norm(xy[-1]-xy[0]),yaw_deg=yaw.sum(),abs_yaw_deg=arc[-1],
             v_last=v[-1],v_min=v.min(),v_max=v.max(),
             first_n=h,first_u=u[:h].mean(),first_steer=s[:h].mean(),
             first_abs_steer=np.abs(s[:h]).mean(),first_yaw_deg=yaw[:h].sum(),
             first_speed_delta=v[h]-v[0] if n>h else None)
    for key,mask in [('reverse',v<-.1),('slow',abs(v)<2),('stalled',abs(v)<.1)]:
        d[key+'_n'] = int(mask.sum())
        d[key+'_longest'] = longest(mask)
    # Half-open [p,q) includes both ticks that cross the 10% and 90% marks.
    if arc[-1]>0:
        p,q = np.searchsorted(arc,arc[-1]*np.array([.1,.9]))
        q += 1
    else:p=q=0
    d.update(turn_begin=p,turn_end=q,turn_n=q-p,
             turn_v_in=v[p] if q else None,turn_u=u[p:q].mean() if q else None,
             turn_abs_steer=abs(s[p:q]).mean() if q else None,
             turn_direction_ratio=abs(yaw[p:q].sum())/abs(yaw[p:q]).sum() if q else None)
    tail = v[q:] if q else v[:0]
    d.update(post_n=len(tail),post_u=u[q:].mean() if len(tail) else None,
             post_abs_steer=abs(s[q:]).mean() if len(tail) else None,
             post_v_in=tail[0] if len(tail) else None,
             post_v_peak=tail.max() if len(tail) else None,
             post_gain=tail[-1]-tail[0] if len(tail)>1 else None,
             post_gain_6=tail[6]-tail[0] if len(tail)>=7 else None)
    return d


def main():
    path = OUT/'stats/maneuvers.csv'
    tmp = path.with_suffix('.tmp')
    with tmp.open('w',newline='') as stream:
        writer = None
        for block,stage in enumerate(['base']+[f'auto{j}' for j in range(10)]):
            with (OUT/f'{stage}.csv').open() as f:
                rows = {int(r['map_id']):r for r in csv.DictReader(f)}
            trace = torch.load(OUT/'traces'/f'{stage}.pt',map_location='cpu',weights_only=True,mmap=True)
            ids = trace['mid'].tolist()
            assert set(rows)==set(ids) and len(ids)==len(rows)==7953
            identities = {i:(r['scenario_id'],r['track_id']) for i,r in rows.items()}
            if block==0:reference = identities
            assert reference==identities
            for k,i in enumerate(ids):
                r = rows[i]
                n = int(r['end'])
                assert n==int(trace['end'][k]) and int(r['y'])==int(trace['y'][k])
                x = trace['motion'][k,:n+1].numpy().astype(float)
                a = trace['a'][k,:n].numpy().astype(float)
                fields = ['map_id','scenario_id','track_id','initial_distance','bearing_deg',
                          'v0','signed_v0','orig','y','end']
                metrics = measures(x,a)
                row = dict(stage=stage,step=block*256,**{s:r[s] for s in fields},
                           **{s:round(float(v),6) if isinstance(v,np.floating) else v for s,v in metrics.items()})
                if writer is None:
                    writer = csv.DictWriter(stream,fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
            print('maneuvers',stage,len(ids))
    tmp.replace(path)


if __name__=='__main__':
    main()
