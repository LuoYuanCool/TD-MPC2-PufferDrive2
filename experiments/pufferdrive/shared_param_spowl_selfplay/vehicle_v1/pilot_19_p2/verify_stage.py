import torch,json,sys,os
from locate import root,find
from collections import Counter
a=sys.argv[1]; k=int(sys.argv[2])
p=find(a,k)
stage=p.parent.parent.name
snap=p.parent/f'resume-{k:08d}.pt'
ck=torch.load(snap,weights_only=False,mmap=True,map_location='cpu')
assert k==ck['gradient_updates']==ck['readout']['updates']==ck['extra19']['k']
assert ck['extra19']['arm']==a and stage==ck['extra19']['stage']
assert all(key in ck for key in ['simulator','collector','optimizer','policy_optimizer','rng','replay','learner','scale'])
assert k==int(ck['model']['actor_update_count'])
assert ck['spec']['risk_bptt']==(k>100000)
assert not ck['extra19']['c']
count=ck['extra19']['count']
assert count['b_updates']>0
if a.startswith('C'):assert ck['extra19']['cohort']==40000
aux_path=p.parent.parent/'logs/aux.jsonl'
logs=[json.loads(l) for l in aux_path.open()]
logs=[r for r in logs if r['step']<=k and (r['step']>50000 if k==100000 else True)]
assert len(logs)>0 and any(r['grad']>0 and r['nt'] for r in logs)
assert all(0<=age<=2000 for r in logs for age in r['ages'])
if k==50000 and a.startswith('C'):
    for n in (10000,20000,30000,40000):
        mids=[x for l in logs if n<l['step']<=n+2000 for x in l.get('cmaps',[])]
        assert len(set(mids))==len(mids)
        part='shared' if n==10000 else a
        rows=torch.load(root/f'branches/{part}/{n}.pt',map_location='cpu',weights_only=True)['rows']
        assert mids==[r['mid'] for r in rows if int(r['T'].max())>3]
summ=dict(arm=a,k=k,stage=stage,full=str(snap),mode=ck['spec']['method'],risk=ck['spec']['risk_bptt'],count=count,
    opt_lr=[g['lr'] for g in ck['policy_optimizer']['param_groups']],ema=ck.get('ema_count'),pid=ck['pid_readings'],scale=float(ck['scale']['value']),
    windows=sum(len(r['ages']) for r in logs),aux_first=logs[0]['step'],aux_last=logs[-1]['step'],nonzero=sum(r['grad']>0 for r in logs),
    plan=sum(int(n>0) for r in logs for n in r['planner_calls']),last_queue=len(ck['extra19']['q']),
    train=ck['train_seconds'],wall=ck['wall_seconds'],io=ck['checkpoint_seconds'])
(root/f'logs/{a}_{k}.json').write_text(json.dumps(summ,indent=2,allow_nan=False))
print('STAGE_OK',a,k,summ['windows'],summ['opt_lr'],summ['plan'])
