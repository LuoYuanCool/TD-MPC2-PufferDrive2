"""Descriptive, supplementary evidence from the accepted D step records."""
import sys,json
from statistics import median
from locate import root
from cohorts17 import write
end=int(sys.argv[1])
rows=[]
with open(root/'D/data/events.jsonl') as f:
    for line in f:
        r=json.loads(line)
        if r['step']>end:break
        if 'impact' in r or 'keep_n' in r:rows.append(r)
def summary(start,stop):
    sub=[r for r in rows if start<r['step']<=stop]
    rank=[r for r in sub if 'impact' in r]
    rescue=[r for r in rank if 'rescue_effect' in r]
    keep=[r for r in sub if 'keep_n' in r]
    p=[r for r in keep if r.get('pi_effect',0)>0 and r['pi_move']>0]
    a=[r for r in rescue if r['rescue_effect']>0 and r['pi_move']>0]
    enc=[r for r in keep if r.get('enc_effect',0)>0 and r['enc_move']>0]
    assert len(rank)==(stop-start)*16//1000
    return dict(start=start,end=stop,rank=len(rank),rank_effect=median(r['impact']/r['adam_move'] for r in rank),
        task_conflict=sum(r['cos']<0 for r in rank),pid_pos=sum(r['pid']>0 for r in rank),pid_max=max(r['pid'] for r in rank),
        rescue=len(rescue),rescue_effective=len(a),rescue_move=median(r['rescue_effect']/r['pi_move'] for r in a),
        nearer=sum(r['teacher_dist']>r['after_dist'] for r in a),farther=sum(r['teacher_dist']<r['after_dist'] for r in a),
        mean_distance_change=sum(r['after_dist']-r['teacher_dist'] for r in a)/len(a),
        keep=len(keep),keep_effective=len(p),keep_move=median(r['pi_effect']/r['pi_move'] for r in p),
        enc_move=median(r['enc_effect']/r['enc_move'] for r in enc),
        keep_maps=sum(r['keep_n'] for r in keep),unique_keep=len(set(m for r in keep for m in r['keep_maps'])),
        directional=sum(r['directed'] for r in keep),directional_batches=sum(r['directed']>0 for r in keep))
s=[summary(k,k+10000) for k in range(0,end,10000)]
s.extend(summary(a,b) for a,b in [(50000,100000),(100000,140000),(50000,140000),(140000,end),(250000,end)] if a<b<=end)
write(root/f'why_{end}.csv',s)
for r in s:
    if r['end']-r['start']>10000:print(r)
