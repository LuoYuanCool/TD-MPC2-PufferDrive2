"""Summarize signed-off training logs on CPU. Training traffic is not SDC test data."""
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STAGES = ('pilot_01/common','pilot_01/D','pilot_02_mppi/T1','pilot_03_actor/R0','pilot_05_ego/R0-LR')

def lines(path):
    with path.open() as f:
        for line in f:
            if line.endswith('\n'):
                yield json.loads(line)

def episodes(log):
    buckets = defaultdict(lambda: defaultdict(float))
    for row in lines(log/'episodes.jsonl'):
        t = row['world_steps']-10000
        if t-row['episode_length']*16 < 0:
            continue
        acc=buckets[((t+4999)//5000)*5000]
        col, off = row['collision_steps']>0, row['offroad_steps']>0
        clean = not (col or off)
        acc['n'] += 1
        acc['safe'] += clean and row['success']
        acc['collision_any'] += col
        acc['offroad_any'] += off
        acc['incident'] += not clean
        acc['timeout'] += clean and not row['success']
        acc['mean_ddr'] += row['ddr_v4_return']
    return buckets

def saturation():
    # Only completed finite action rows. Each rolling checkpoint overlaps prior ones.
    import torch
    torch.set_num_threads(1)
    out=ROOT/'logs/sat.json'
    sat=json.loads(out.read_text()) if out.exists() else {}
    for name in STAGES:
        ck=ROOT/name/'checkpoints/resume.pt'
        if not ck.is_file():
            continue
        ver=str(ck.stat().st_mtime_ns)
        if any(row['mtime']==ver for row in sat.values()):
            continue
        obj=torch.load(ck,weights_only=False,mmap=True,map_location='cpu')
        k=obj['gradient_updates']
        r=obj['replay']['fields']
        t=r['collection_world_step']-10000
        end=k//5000*5000
        for i in range(max(5000,end-15000),end+1,5000):
            a=r['action'][(t>i-5000)&(t<=i)]
            # The initial row of a replay life has no preceding control (both axes NaN).
            a=a[~a.isnan().all(-1)]
            if len(a) and (str(i) not in sat or len(a)>sat[str(i)]['stored_actions']):
                assert torch.isfinite(a).all()
                u,d=(a.abs()>.95).float().mean(0).tolist()
                sat[str(i)]=dict(mtime=ver,step=k,stored_actions=len(a),sat_u=u,sat_steer=d)
    out.write_text(json.dumps(sat,indent=2))

def summarize():
    rows=[]
    path=ROOT/'logs/sat.json'
    sat=json.loads(path.read_text()) if path.exists() else {}
    for name in STAGES:
        log=ROOT/name/'logs'
        if not (log/'progress.jsonl').is_file():
            continue
        e=episodes(log)
        diag=list(lines(log/'training.jsonl'))
        previous=0
        for p in lines(log/'progress.jsonl'):
            k=p['step']
            b=e[k]
            n=int(b['n'])
            assert n>0 and n==b['safe']+b['incident']+b['timeout']
            detail=[x for x in diag if k-5000<x['gradient_updates']<=k]
            d=p['metrics']
            full=d if 'pi_loss' in d else detail[-1]['metrics']
            row=dict(step=k,stage=p['stage'],time=p['time'],n=n,
                     **{key:v/n for key,v in b.items() if key!='n'},
                     per_sec=5000/(p['train_seconds']-previous),rows=p['rows'],
                     actor_diag_at=k if 'pi_loss' in d else detail[-1]['gradient_updates'],
                     pi_loss=full['pi_loss'],pi_grad_norm=full['pi_grad_norm'])
            for key in ['total_loss','consistency_loss','reward_loss','cost_value_loss','task_loss','grad_norm']:
                row[key]=d.get(key,full[key])
            for key in ['lambda_eff','beta','p_obs','d_k','ema_cost']:
                row[key]=p['pid'][key]
            for key in ['stored_actions','sat_u','sat_steer']:
                row[key]=sat.get(str(k),{}).get(key)
            rows.append(row)
            previous=p['train_seconds']
    if rows:
        path=ROOT/'logs/rl.csv'
        tmp=path.with_suffix('.tmp')
        with tmp.open('w') as f:
            w=csv.DictWriter(f,fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
        os.replace(tmp,path)
        for v in rows[-2:]:
            print('{stage} {step} n={n} safe={safe:.3f} inc={incident:.3f} timeout={timeout:.3f} reward={mean_ddr:.3f} WM={total_loss:.3f} actor_grad={pi_grad_norm:.3g} PID={lambda_eff:.4g} {per_sec:.1f}/s'.format(**v))

if __name__=='__main__':
    if '--sat' in sys.argv:
        saturation()
    summarize()
