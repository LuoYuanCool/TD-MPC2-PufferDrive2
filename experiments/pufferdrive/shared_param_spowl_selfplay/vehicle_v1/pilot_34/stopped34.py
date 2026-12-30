"""Read the single stopped Pilot34 run. No environment, trainer or inference is launched."""
import csv, hashlib, os, math, json, gzip
from collections import Counter
from pathlib import Path
import torch
import numpy as np
from audit34 import J,L,read,lines
from clock34 import FOLLOW

D=J/'tables'
Z=J.resolve().parent/'p34_stop_analysis_48722'
C=J/'ck'
ck=read(C/'latest.json')
n=ck['k']
assert (J/'STOP').is_file() and n==48722 and ck['reason']=='user_stop' and ck['anchor'] is None
assert read(J/'train.json')['stage']=='stopped'
assert ck['run']=='P34-20261230-seed1'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<22),b''): h.update(b)
    return h.hexdigest()
def write(name,rows):
    with (D/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader();w.writerows(rows)
pt=C/ck['file']
assert pt.stat().st_size==ck['size'] and sha(pt)==ck['sha']
x=torch.load(pt,map_location='cpu',mmap=True,weights_only=False)
assert x['actor']==ck['actor'] and x['k']==x['readout']['updates']==n
assert x['global_cursor']==ck['cursor']==n%16 and x['world']==10000+n+14
assert x['version']==48000 and x['memory']['order']['frame']==1 and x['memory']['gate']['used']
for o in ('optim','pi_optim'):
    assert {int(m['step']) for m in x[o]['state'].values()}=={n}
for name,b in ck['offsets'].items():
    assert ((L/name).stat().st_size if (L/name).exists() else 0)==b
a=J/'archive/stop_48722'
a.mkdir(parents=True,exist_ok=True)
for src in (pt,C/'latest.json'):
    dst=a/src.name
    if not dst.exists():os.link(src,dst)
    assert os.path.samefile(src,dst)
data=dict(run=ck['run'],step=n,world=x['world'],replay_rows=x['replay']['total_rows'],adam_steps=[n,n],
          raw=x['actor'],sha256=ck['sha'],cursor=x['global_cursor'],pending=14,version=x['version'],
          frame=x['memory']['order']['frame'],extra_used=bool(x['memory']['gate']['used']),offset_match=True)
g=list(lines(L/'gates.jsonl')); packets=list(lines(L/'packets.jsonl'))
assert [v['k'] for v in packets]==list(range(0,n,1000))
assert len(g)==len({v['s'] for v in g})==ck['clock']['gate_decision']
K=np.memmap(L/'K.f32',dtype='f',mode='r',shape=(n,2,517,2))
assert not K[0,0].any()
gmap={u['s']:u for u in g}
rows=[]
for b in range(0,n,1000):
    u=K[b:b+1000,1].copy();t=b+len(u)
    for s in range(b+1,t+1):
        if s not in gmap:continue
        v=gmap[s]; y=v['scores'];win=v['win'];c=v['c']
        good=[i for i,q in enumerate(y) if q['deltaS']>0 and q['deltaS']>q['deltaI']]
        choice=max(good,key=lambda i:(y[i]['deltaS']-y[i]['deltaI'],y[i]['deltaS'],-y[i]['cost'],-i)) if good else 0
        assert win==choice and v['written']==bool(win)
        assert abs(c-(np.clip(v['d'],-.35,.35)-v['d']))<1.e-9
        assert all(q['deltaS']==q['gained']-q['lost'] for q in y)
        if win:u[s-b-1,516 if win==1 else 512,0]+=np.float32(win*c)
        z=y[win] if y else dict(deltaS=0,deltaI=0,gained=0,lost=0)
        rows.append(dict(step=s,extra=v['extra'],rolls=v['real'],d=v['d'],c=c,post=v['post'],winner='ABC'[win],
             effect=v['action'][0],**{k:z[k] for k in ['deltaS','deltaI','gained','lost']}))
    assert np.array_equal(u[:-1],K[b+1:t,0])
    assert np.array_equal(u[-1],K[t,0] if t<n else x['model']['_pi.K'].numpy())
    assert np.any(K[b:t,1]!=K[b:t,0],axis=(1,2)).all()
    assert sum(packets[b//1000]['ledger'].values())+sum(q['real'] for q in g if b<q['s']<=t)<=696
write('all_decisions',rows)
data.update(K_continuous=n,K_norm=float(x['model']['_pi.K'].norm()),decisions=len(rows),real_decisions=sum(v['rolls']>0 for v in rows),
    winners=dict(Counter(v['winner'] for v in rows)),changed=sum(v['effect']>0 for v in rows),
    selected_changes={k:sum(v[k] for v in rows) for k in ['gained','lost','deltaS','deltaI']},
    packet_rolls=sum(sum(p['ledger'].values()) for p in packets),gate_rolls=sum(v['real'] for v in g),
    packet_sec=sum(v['elapsed'] for v in packets),packet_stats={k:sum(z[k] for z in packets) for k in ['winners','joint','roots','responses','frames']})
print('Checkpoint and writes OK',flush=True)
nz=Counter();sums=Counter();age=Counter();late=Counter();ratio={};pids=set();pairs=set()
for s,(v,m) in enumerate(zip(lines(L/'steps.jsonl'),lines(L/'samples.jsonl'),strict=True),1):
    assert s==m['step']==v['step'] and len(m['pairs'])==v['pair_count']==8 and len(m['rows'])==v['solve_rows']
    assert v['drift_n']>0 and v['K_bound']<=.10001
    assert (s in gmap)==bool(v['gate_decision'])
    pids.add(v['lam'])
    for k in ('pi_change','pi_action','E_action','F_actual','main','E_pair_clipped','E_new_clipped','E_response_clipped','F_pair_clipped',
              'F_response_clipped','F_level_clipped','F_scene_clipped','dir3_valid','dir3_grad','dir3_applied','dir3_added','main_delta',
              'K_delta','K_long','K_turn','new_rows','old_rows','response_rows','new_nz','old_nz','response_nz'):
        assert math.isfinite(v[k])
        nz[k]+=int(v[k]>0)
    for k in ('new_rows','old_rows','response_rows','new_rhs','new_after','old_rhs','old_after','response_rhs','response_after',
              'direction_hits','flip','pair_count','dir3_valid','joint_pairs','gate_accept'):
        sums[k]+=v[k]
    sums['outside']+=abs(v['drift_d'])>.35
    sums['after']+=abs(v['post_d'])>.35
    pairs.update(tuple(k) for k in m['pairs'])
    for r in m['rows']:
        if r[0]!=1:continue
        gap=v['packet_start']-r[1]
        for bucket in ([age,late] if 30000<s<=40000 else [age]):
            bucket['total']+=1;bucket['same']+=gap==0;bucket['age_ge10k']+=gap>=10000
assert s==n
for key in ('new','old','response'):
    ratio[key]=1-sums[key+'_after']/sums[key+'_rhs']
probes=[read(J/f'proof/probe_{s}.json') for s in range(1,n+1,1000)]
assert all(t['bptt']==[True,True] and t['imagine_h']==3 for t in probes)
write('stop_probes',probes)
probe_fields=[k for k in probes[1] if k.endswith('_written') and k!='dir3_written']+['new_K_effect','old_K_effect','response_K_effect','new_action_effect','old_action_effect','response_action_effect',
 'dir3_written','dir3_action','E_pair_action','E_new_action','E_response_action','F_pair_state_without','F_response_state_without']
hold=list(lines(L/'holdout.jsonl'))
data.update(nz=nz,sums=sums,unique_pairs=len(pairs),aging=age,period_30to40=late,rhs_reduction=ratio,pid=list(pids),probe_count=len(probes),
    probe_nz={k:sum(v[k]>0 for v in probes if k in v) for k in probe_fields},
    probe_eligible={k:sum(k in v for v in probes) for k in probe_fields},holdout=dict(n=len(hold),hits=sum(v['hits'] for v in hold),
       valid=sum(v['valid'] for v in hold),empty=sum(not v['valid'] for v in hold)))
follow=list(lines(L/'follow.jsonl'))
assert {(v['k'],v['m'],h) for v in lines(L/'enroll.jsonl') for h in FOLLOW if v['k']+h<=n}=={(v['k'],v['m'],v['gap']) for v in follow}
hist={};results=[]
for h in FOLLOW:
    due=[v for v in follow if v['gap']==h]
    for v in due:
        key=v['k'],v['m']
        hist[key]=bool(hist.get(key,True) and v['joint'] and not v['harm'])
    results.append(dict(gap=h,n=len(due),all_targets=sum(v['target'] for v in due),joint=sum(v['joint'] for v in due),
        joint_no_harm=sum(int(v['joint'] and not v['harm']) for v in due),all_due_no_harm=sum(hist[v['k'],v['m']] for v in due)))
write('strict_follow',results)
data.update(follow=results)
print('Step logs OK',flush=True)

import pandas as pd
from score34 import arr,delta
keys=['map_id','scenario_id','track_id']
def load(p):
    r=pd.read_csv(p,dtype={'scenario_id':str}).set_index(keys)
    assert len(r)==4861 and r.index.is_unique
    return r
ref=load(J/'eval_all/1000.csv')
wide=ref[['sdc']].copy()
for k in range(1000,49000,1000):
    r=load(J/f'eval_all/{k}.csv').loc[ref.index]
    assert (r.sdc==ref.sdc).all()
    wide[str(k)]=r.y
m=read(Z/'48722.json')
assert m['run']==ck['run'] and m['actor']==x['actor'] and m['csv']==sha(Z/'48722.csv')
assert m['split']=='dev' and m['version']=='raw' and m['seed']==20261119
tail=load(Z/'48722.csv').loc[ref.index]
assert (tail.sdc==ref.sdc).all()
for k in ('success','collision','offroad','timeout'):
    assert m[k]==arr(tail.y.values)[k]
wide['supplement_48722']=tail.y
wide.to_csv(D/'vehicle_outcomes.csv.gz',compression='gzip')
stop=tail.y.to_numpy()
data.update(supplement=m,vs48k=delta(wide['48000'].to_numpy(),stop),vs18k=delta(wide['18000'].to_numpy(),stop))
turn=tail[['steer_'+str(k) for k in range(11)]].to_numpy()
a,b=turn[:,:-1],turn[:,1:]
mask=np.isfinite(a)&np.isfinite(b)
opp=(abs(a)>.95)&(abs(b)>.95)&(a*b<0)&mask
data['reversal']=[int(opp.sum()),int(mask.sum()),int(opp.any(1).sum())]
changes=[]
for k in (30000,43000,48722):
    source=wide[str(k)].to_numpy() if k!=n else stop
    for p in sorted(Z.glob('*_'+str(k)+'_*.csv')):
        if not p.name.startswith(('mix_','fac_','path_')):continue
        v=load(p).loc[ref.index].y.to_numpy()
        changes.append(dict(step=k,name=p.stem,base=int((source==0).sum()),**arr(v),**delta(source,v)))
write('paired_existing_interventions',changes)
s=pd.read_csv(D/'raw_scores.csv')
assert np.array_equal(s.step,range(1000,49000,1000))
data.update(last5=float(s.rate.tail(5).mean()),last10=float(s.rate.tail(10).mean()),last10_min=float(s.rate.tail(10).min()),
            worst=int(s.loc[s.success.idxmin(),'step']),peak=int(s.loc[s.success.idxmax(),'step']),
            drawdown=int((s.success.cummax()-s.success).max()),same_steps=len(changes))
(J/'proof/stop_48722.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
print('Verified stopped run, frozen supplement, interventions',len(changes))
# Additional descriptive statistics on existing records only.
split=read(Path('split.json'))
pre={v['map_id'] for v in lines(L/'preheat.jsonl')}
during={v['map_id'] for v in lines(L/'episodes.jsonl')}
seen=[]
for nm,ids in [('warm',pre),('train',during),('union',pre|during)]:
    seen.append(dict(source=nm,maps=len(ids),dev=len(ids.intersection(split['dev'])),confirm=len(ids.intersection(split['confirm']))))
write('completed_episode_overlap',seen)
bins=[]
for k in [18000,29000,30000,40000,42000,43000,48000,48722]:
    t=load(J/f'eval_all/{k}.csv') if k!=n else tail
    left=(t.steer_0<-.95)
    early=(t.y==2)&(t.steps<=10)
    bins.append(dict(step=k,negative_sat=int(left.sum()),positive_sat=int((t.steer_0>.95).sum()),early_off=int(early.sum()),
                    negative_sat_early_off=int((left&early).sum()),**arr(t.y.to_numpy())))
write('steering_at_reset',bins)
meta=read(J/'proof/config.json')
stats=dict(exposure=seen,device=meta['device'],elapsed_to_stop=ck['time']-__import__('datetime').datetime.fromisoformat('2026-12-30T02:15:27+08:00').timestamp(),
           head_to_end=delta(wide['18000'].to_numpy(),wide['48000'].to_numpy()),
           any_30_40=int((wide[[str(k) for k in range(30000,40001,1000)]]==0).any(axis=1).sum()),
           old_drift_wins=sum(v['old_without_drift']>v['old_with_drift'] for v in probes))
print(stats,flush=True)
(J/'proof/stop_48722.json').write_text(json.dumps(dict(**data,details=stats),indent=2,allow_nan=False)+'\n')
