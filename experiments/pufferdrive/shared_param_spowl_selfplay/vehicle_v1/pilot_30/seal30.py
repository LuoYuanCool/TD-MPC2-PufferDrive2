"""Read-only training-state verification. Does not instantiate an environment or run models."""
from check_replay30 import *
from clock30 import check as clock_check,budget
import fcntl,csv
k=296497
c=J/'ck'
assert (J/'STOP').exists() and not (J/'proof/final.json').exists()
tr=json.loads((J/'train.json').read_text())
assert tr['k']==k and tr['stage']=='stopped' and tr['run']==RUN
for name in ('train','supervise','terminal','observe','eval','self'):
 with (J/f'{name}.lock').open('rb') as h:fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
meta=json.loads((c/'latest.json').read_text())
assert meta['k']==k and meta['reason']=='user_stop' and not meta['anchor']
check(k)
p=c/meta['file']
x=torch.load(p,mmap=True,map_location='cpu',weights_only=False)
assert x['k']==k==x['steps']['base_applied']==x['replay']['outcome_counts']['updates']
assert x['world']==306512 and x['global_cursor']==1 and x['batch'] is not None
assert x['flags'] is not None and x['ema'] is None
assert x['origin']==sha(J/'proof/zero.json') and x['packet']['sha']==sha(J/'packet/296000.pt')
for name in ('optim','pi_optim'):assert {int(v['step']) for v in x[name]['state'].values()}=={k}
for n,v in meta['offsets'].items():
 f=J/'logs'/n
 assert (f.stat().st_size if f.exists() else 0)==v
assert clock_check(J/'logs/committed.csv',False)==k
budget(J/'logs/packets.csv',k,False)
out=c/f'hold_{k}.pt'
if not out.exists():os.link(p,out)
assert p.samefile(out)
atom(c/f'hold_{k}.json',dict(meta,file=out.name),True)
rows=[]
for src in sorted(c.glob('*.pt')):
 m=src.with_suffix('.json')
 if not m.exists():m=J/'proof'/m.name
 d=json.loads(m.read_text()) if m.exists() else {}
 rows.append([str(src.resolve()),src.stat().st_size,src.stat().st_ino,d.get('k'),d.get('sha'),d.get('reason')])
with (J/'proof/server_checkpoints.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['path','bytes','inode','k','recorded_sha','reason']);w.writerows(rows)
record=dict(run=RUN,k=k,world=x['world'],cursor=x['global_cursor'],pending=15,actor=x['actor'],model_file=str(out.resolve()),sha=meta['sha'],clock=x['steps'],
    replay=x['replay']['total_rows'],history=len(x['memory']['hist']),queue=len(x['memory']['queue']),version=x['version'],stage='T1',adam=k,ema=False,
    stop_exists=True,locks_released=True,metadata=meta)
atom(J/'proof/stopped_verified.json',record,True)
print('VALID',k,str(out),record['sha'])
