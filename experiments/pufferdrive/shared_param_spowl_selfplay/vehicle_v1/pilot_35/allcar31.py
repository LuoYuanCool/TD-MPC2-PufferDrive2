"""All-car dev output and simple paired comparisons. Only needs the standard library."""
import csv
from pathlib import Path
import json
import argparse
from statistics import mean

PLATEAU=tuple(range(100000,225001,5000))
TAIL=tuple(range(330000,350001,5000))
GRID=(25000,50000)+PLATEAU+(250000,280000,300000)+TAIL

def save_all(path, rows):
    """rows are ALL eval11.rollout outputs across the full dev roster for one raw checkpoint."""
    data=[(int(r['map_id']),str(r['scenario_id']),int(r['track_id']),int(r['is_sdc']),
           int(r['outcome']),int(r['steps'])) for r in rows]
    keys={(m,t) for m,_,t,_,_,_ in data}
    if len(data)!=4861 or len(keys)!=4861 or len({m for m,t in keys})!=768 or sum(r[3] for r in data)!=768:
        raise ValueError('This is not the complete 768-map / 4861-vehicle dev roster')
    if not all(r[4] in range(4) for r in data):raise ValueError('missing first outcome')
    dst=Path(path);dst.parent.mkdir(parents=True,exist_ok=True)
    tmp=dst.with_suffix('.tmp')
    with tmp.open('w',encoding='utf8',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['map_id','scenario_id','track_id','sdc','y','steps'])
        writer.writerows(data)
    tmp.replace(dst)

def read(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as stream:
        rows=list(csv.DictReader(stream))
    out={(int(r['map_id']),r['scenario_id'],int(r['track_id']),int(r['sdc'])):int(r['y']) for r in rows}
    if len(rows)!=4861 or len(out)!=4861 or not set(out.values())<=set(range(4)):
        raise ValueError(f'bad rows in {path}')
    return out

def metric(a):
    n=len(a)
    c=[sum(v==j for v in a.values()) for j in range(4)]
    return dict(success=c[0],collision=c[1],offroad=c[2],timeout=c[3],
                rate=100*c[0]/n,incident_rate=100*(c[1]+c[2])/n)

def paired(b,d):
    if b.keys()!=d.keys():raise ValueError('vehicle roster mismatch')
    gain={k for k in b if b[k]!=0 and d[k]==0};lost={k for k in b if b[k]==0 and d[k]!=0}
    return dict(gain=len(gain),lost=len(lost),net=len(gain)-len(lost),
                mixed_maps=len({k[0] for k in gain}&{k[0] for k in lost}),
                ok_to_incident=sum(d[k] in (1,2) for k in lost),
                incident_to_ok=sum(b[k] in (1,2) for k in gain))

def window(panel,grid):
    missing=[k for k in grid if k not in panel]
    if missing:return dict(missing_steps=missing)
    result={}
    for arm in ('B','D'):
        measures=[metric(panel[k][arm]) for k in grid]
        rates=[r['rate'] for r in measures]
        result[arm]=dict(mean=mean(rates),bottom3=mean(sorted(rates)[:3]),worst=min(rates),
                         incident_mean=mean(r['incident_rate'] for r in measures),
                         every_point_over95=all(v>95 for v in rates))
    result['delta_pp_D_minus_B']=result['D']['mean']-result['B']['mean']
    if len(grid)>=6:
        def stable(arm,steps):
            return set.intersection(*[{key for key,y in panel[k][arm].items() if y==0} for k in steps])
        start={arm:stable(arm,grid[:3]) for arm in ('B','D')}
        common=start['B']&start['D']
        for arm in ('B','D'):
            finish=stable(arm,grid[-3:])
            result[arm].update(common_start=len(common),kept_common=len(common&finish),
                   common_retention_pct=100*len(common&finish)/len(common) if common else None,
                   gained_stability=len(finish-start[arm]),lost_stability=len(start[arm]-finish),
                   common_to_incident=sum(any(panel[k][arm][i] in (1,2) for k in grid[-3:]) for i in common))
    return result

def report(root):
    panel={};points={};ids=None
    for k in GRID:
        pair={}
        for arm in ('B','D'):
            path=Path(root)/arm/f'{k}.csv'
            if not path.exists():continue
            a=pair[arm]=read(path)
            if ids is None:ids=set(a)
            if ids!=a.keys():raise ValueError(f'roster changed for {arm} at {k}')
        if pair:points[k]={arm:metric(v) for arm,v in pair.items()}
        if len(pair)==2:
            panel[k]=pair
            points[k]['D_vs_B']=paired(pair['B'],pair['D'])
    return dict(plateau=window(panel,PLATEAU),tail=window(panel,TAIL),checkpoints=points)

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('eval_dir',help='directory with B/<step>.csv and D/<step>.csv')
    print(json.dumps(report(cli.parse_args().eval_dir),ensure_ascii=False,indent=2))

