"""Pilot18 paired study. All trainable state and examples originate inside pilot_18."""
from sim18 import *
from learn18 import update,turn
from guard18 import Guard,prepare
from traj17 import windows
import correct17 as old
from time import monotonic

OUT=ROOT/'formal'
KEYS=['a','n','z','motion','length','terminal','mid']

def replay(parts):
    # Successful interventions made while the Actor itself failed. No autonomous successes enter here.
    current=parts[-1]['demo']
    history=[r['demo'] for r in parts[:-1]]
    assert all(r['n'].sum()==len(r['a']) for r in history+[current])
    return {k:torch.cat([r[k] for r in [current]+history]) for k in KEYS},len(current['a'])

def configure(cache,shared,ck,first,m):
    # No parameters, calibration, or replay copied from the mechanism diagnosis.
    root=OUT/'base'
    root.mkdir(parents=True,exist_ok=True)
    groups={int(r['map_id']):r for r in read(shared/'base.csv')}
    assert set(groups)==set(sim.train) and not set(groups).intersection(sim.dev)
    if not (root/'dev-1.csv').exists():measure(root,-1,m,read(shared/'base.csv'))
    if not (root/'dev0.csv').exists():measure(root,0,ck['head'],read(shared/'auto0.csv'))
    if not (root/'bank.pt').exists():prepare(groups,cache,first,m,root/'bank.pt')
    d=first['demo']
    p=old.pool(cache,[first])
    p['new']['n']=p['new']['n'][:0]
    draws=old.sample(p,len(d['a']),256,16)
    model={k:v.clone().requires_grad_() for k,v in ck['head'].items()}
    cfg,info=old.calibrate(model,d,p,draws,windows(d))
    dump(root/'calibration.json',info)
    print('CALIBRATION',cfg,info['probe'],flush=True)

def run(arm):
    t=monotonic()
    m=frozen(C)
    cache=get(C/'cache.pt')
    first=get(C/'data0.pt')
    agenda=load(C/'plan.json')
    parent=digest(sim.EMA)
    assert parent==cache['parent_id']==first['parent_id']==agenda['parent_id']
    assert first['source']==digest(C/'warm.pt') and agenda['train']==sim.train
    ck=get(C/'warm.pt')
    old.checked_step(ck,parent,256)
    if arm=='setup':
        configure(cache,C,ck,first,m)
        return
    assert arm in ['A','B','C','D']
    folder=OUT/arm
    folder.mkdir(exist_ok=True)
    groups={int(r['map_id']):r for r in read(C/'base.csv')}
    cfg=load(OUT/'base/calibration.json')['config']
    parts=[first]
    for b in range(1,10):
        cp=folder/f'round{b}.pt'
        if not cp.exists():
            d,split=parts[-1]['demo'],None
            if arm=='D' and b>1:d,split=replay(parts)
            ctrl=None
            if arm in ('C','D') or (arm=='A' and b==1):
                bank=get(OUT/'base/bank.pt')
                limits=load(OUT/'A/limits.json') if arm!='A' else None
                ctrl=Guard(bank,parts,ck['head'],limits)
            ck=update(ck,cache,parts,d,'A' if arm=='A' else 'F',cfg,folder,b,groups,ctrl,split)
        else:ck=get(cp)
        old.checked_step(ck,parent,(1+b)*256)
        if b<9:
            dp=folder/f'data{b}.pt'
            if not (folder/f'auto{b}.csv').is_file():
                part,rows=collect(C,folder,b,ck,cache['base'],agenda,parts)
            else:
                part=get(dp)
                rows=read(folder/f'auto{b}.csv')
            assert part['parent_id']==parent and part['source']==digest(cp)
            parts.append(part)
        else:
            rows=None
        if not (folder/f'dev{b}.csv').exists():measure(folder,b,ck['head'],rows)
        print('ROUND_DONE',arm,b,round(monotonic()-t,1),flush=True)
    full=get(sim.EMA)['model']
    for key in ['_pi.2.weight','_pi.2.bias']:assert torch.equal(full[key][2:],ck['head'][key][2:])
    output=dict(model=dict(full,**ck['head']),parent_id=parent,step=2560,arm=arm,seed=909,variant='deterministic_actor')
    save(folder/'policy.pt',output)
    loaded=get(folder/'policy.pt')['model']
    assert all(torch.equal(v,loaded[k]) if torch.is_tensor(v) else loaded[k]==v for k,v in output['model'].items())
    dump(folder/'complete.json',dict(arm=arm,steps=2560,parent=parent,actor=digest(cp),policy=digest(folder/'policy.pt')))
    print('FORMAL_DONE',arm,round(monotonic()-t,1))

if __name__=='__main__':run(sys.argv[1])
