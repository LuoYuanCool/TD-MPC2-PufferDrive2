"""Monitoring only. Same fork/censoring rule and 5K bins as results12.training."""
import json
from pathlib import Path
import numpy as np
from summary11 import read, write

ROOT = Path(__file__).resolve().parent
base = ROOT/'runs/s1'
logs = base/'C/logs'


def lines(filename):
    with (logs/(filename+'.jsonl')).open() as f:
        return [json.loads(s) for s in f if s.endswith('\n')]


def summarize():
    windows = lines('windows')
    if not windows:
        return
    end = windows[-1]['step']
    episodes = [e for e in lines('episodes') if e['world_steps']-10000 <= end]
    events = [(r['step'],y) for r in lines('events') if r['step']<=end for y in r['codes']]
    times, values, labels = [], [], []
    for e, (t,y) in zip(episodes,events,strict=True):
        assert e['world_steps']==t+10000 and (e['episode_cost']>0)==(y in (1,2))
        assert (y==0)==(e['success'] and not e['episode_cost'])
        if t-16*e['episode_length']>=200000:
            times.append(t)
            values.append(e['ddr_v4_return'])
            labels.append(y)
    times, values, labels = map(np.asarray,(times,values,labels))
    d = {int(r['step']):r for r in read(ROOT.parent/'pilot_12/runs/s1/windows5k.csv') if r['group']=='D'}
    rows = []
    last = 0.
    for w in windows:
        step = w['step']
        ix = (step-5000 < times) & (times<=step)
        metrics = w['metrics']
        counts = np.bincount(labels[ix],minlength=4)
        r = dict(step=step,n=ix.sum(),raw=values[ix].mean(),safe=counts[0],collision=counts[1],
                 offroad=counts[2],timeout=counts[3],safe_pct=100*counts[0]/ix.sum(),
                 D_pct=float(d[step]['safe_pct']),delta_pp=100*counts[0]/ix.sum()-float(d[step]['safe_pct']),
                 peak_gib=w['peak_gib'],speed=5000/(w['seconds']-last))
        r.update({k:metrics[k] for k in ('pi_loss','consistency_loss','task_loss','cost_value_loss',
                  'pi_grad_norm','sat_accel','sat_steer','lambda_eff','p_td','task_td','total_loss','grad_norm')})
        assert np.isfinite(list(r.values())).all()
        last = w['seconds']
        rows.append(r)
    write(base/'windows5k.csv',rows)
    print('last 5K', {k:round(float(v),6) for k,v in rows[-1].items()})


if __name__=='__main__':
    summarize()
