"""Complete failure dossier without changing the pre-registered gate, thresholds or CSV inputs."""
from panel21 import *
from gate21 import verify
from check21 import load,sha
from files21 import key as diskkey
from worker import torchload
import datetime,importlib.metadata,subprocess
def lineage(a):
 d=R/a/'pilot_01/D'
 logs=d/'logs'
 full=[]
 for k in (120000,140000):
    p=d/f'checkpoints/resume-{k:08d}.pt'
    ck=torchload(p)
    assert ck['gradient_updates']==ck['readout']['updates']==ck['pid_post']['n']+100000==k
    assert 'anchor' not in ck['replay']
    for name in ['policy_optimizer','optimizer']:
        assert all(int(t['step'])==k and 'exp_avg' in t and 'exp_avg_sq' in t for t in ck[name]['state'].values())
    assert ck['extra20']['last']==k-39 and ck['extra20']['arm']==a and ck['extra20']['count']['ranking']==k//1000*16
    assert ck['extra20']['bytes']==sum(len(s) for s in (R/a/'data/events.jsonl').read_bytes().splitlines(True) if json.loads(s)['step']<=k)
    assert all((logs/f'{name}.jsonl').stat().st_size>=offset for name,offset in ck['offsets'].items())
    full.append(dict(k=k,rows=ck['replay']['total_rows'],sha256=checked[str(p)]['sha256'],offsets=ck['offsets'],events=ck['extra20']['bytes'],last=ck['extra20']['last']))
 text=(R/f'logs/{a}.log').read_text()
 assert text.count('100,000 -> 120,000')==text.count('120,000 -> 140,000')==1
 assert len([x for x in text.splitlines() if 'AUDIT '+a+' ' in x])==40
 assert [q['gradient_updates'] for q in lines(logs/'training.jsonl')]==list(range(102000,140001,2000))
 assert sha(logs/'samples.jsonl')==get(out/'control.json')['base_sample']
 blocks=[get(out/f'actionchecks/{a}/{k}.json') for k in range(100000,140000,1000)]
 assert all(x['source']==sha(R/f'{a}/data/{x["k"]}.json') and x['packet']==checked[str(R/f'bulk/{a}/pairs/{x["k"]}.pt')]['sha256'] for x in blocks)
 assert all(checked[str(d/f'checkpoints/step-{k:08d}.pt')]['sha256']==get(R/f'dev/{a}/{k}.json')['sha'] for k in range(105000,140001,5000))
 return dict(arm=a,commits=full,evidence=blocks)
def summary():
 import sys,platform
 assert (R/'logs/phase').read_text().strip()=='stage1_analysis'
 g=get(R/'stage1_gate.json')
 assert g['decision']=='FAIL' and not g['tests']['minimum'] and g['stats']['D']['minimum']<=523 and not g['formal_authorized']
 assert g['inputs']==verify()
 assert not (R/'Formal').exists() and not list((R/'confirm').glob('*/*.csv'))
 v=get(out/'contrast_140000.json')['groups']
 d=v['D'];a=v['A']
 comp=dict(total=d['success']>=2506,overA=d['success']-a['success']>=31,minimum=d['minimum']>=571 and d['minimum']>=a['minimum'],
     crashes=d['accident']<=560 and d['accident']<=a['accident'],stable_gain=d['gain']>=56 and d['gain']>a['gain'],stable_hurt=d['hurt']<=65 and d['hurt']<=a['hurt'])
 assert g['tests']==comp
 assert get(R/'bulk/A/pairs/100000.json')['pairs']==get(R/'bulk/D/pairs/100000.json')['pairs']
 assert get(R/'bulk/A/pairs/101000.json')['sha']!=get(R/'bulk/D/pairs/101000.json')['sha']
 env=dict(python=sys.version,executable=sys.executable,platform=platform.platform(),versions={x:importlib.metadata.version(x) for x in ['torch','numpy','tensordict','torchrl']},
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader'],text=True).strip())
 dump('environment.json',env)
 lineage_checks=[lineage(a) for a in ['A','D']]
 times={}
 for a in arms:
    tr=lines(base(a)/'pilot_01/D/logs/training.jsonl')
    times[a]={}
    for k in [120000,140000]:
        q=next(x for x in tr if x['gradient_updates']==k)
        times[a][k]={s:q[s] for s in ('train_seconds','wall_seconds','checkpoint_seconds','timestamp','training_agent_transitions','peak_gpu_bytes')}
    if a!='D20':times[a]['boundary']=get(base(a)/'pilot_01/D/logs/last_boundary.json')
    times[a]['eval']=sum(get(p)['seconds'] for p in (R/'dev'/a).glob('*.json') if 100000<int(p.stem)<=140000)
    times[a]['weak']=sum(get(p)['seconds'] for p in (out/'weak'/a).glob('*.json'))
    times[a]['probes']=get(R/f'heldout/diagnostic/{a}_140000.json')
 dump('time.json',times)
 g['review']=dict(preliminary_sha256=sha(R/'stage1_gate.json'),verified=comp,source=sha(R/'review21.py'),env=env,early=get(out/'120k.json'),lineage=lineage_checks,
    anomalies=['Preflight log path fixed before any control updates','NaN positions in collector compared by byte identity in restart test',
        'Uniform future intervention excluded identically for A and D; A comparison with D20 reflects this common eligibility change',
        'I/O stalls; byte-identical rolling checkpoint module moved to private NVMe at 110k boundary','Charges for unassisted tests, verification and supplemental runs separated'],
    timings=times,results=read(out/'changes_140000.csv'),budget=read(out/'budget_140000.csv'),exposure=read(out/'channel_summary_140000.csv'),
    confirm=False,formal=False,reason='Development minimum was already missed at 120k. Complete the specified paired interval only.')
 dump('stage1_gate.json',g)
 print('VERIFIED',comp)
if __name__=='__main__':
 checked={r['path']:r for r in read(out/'binaries.csv')}
 for p,q in checked.items():assert diskkey(Path(p))==q['key']
 summary()
