import torch,sys,json,numpy as np
from pathlib import Path
from train_optim import check_equal
torch.set_num_threads(1)
def read(p):
    return torch.load(p,weights_only=False,mmap=True,map_location='cpu')
def cc(a,b):
    return float((a-b).norm())
def first():
    v=[read(a+'/update1.pt') for a in ['Off','B0','B1']]
    z=v[0]
    result=[]
    for i,r in enumerate(v):
        for key in ('entry','batch','base_norm','raw','rng'):check_equal(r[key],z[key],key)
        torch.testing.assert_close(r['total'],r['raw']+r['grad'],atol=0,rtol=0)
        torch.testing.assert_close(r['m'],r['total']*.1,rtol=1e-5,atol=1e-8)
        torch.testing.assert_close(r['v'],r['total'].square()*.001,rtol=1e-5,atol=1e-9)
        changed=[k for k,t in r['model'].items() if torch.is_tensor(t) and not torch.equal(t,z['model'][k])]
        assert all(k.startswith(('task_values.','target_task_values.','_pi.')) for k in changed),changed
        result.append(dict(arm=['Off','B0','B1'][i],before_clip=r['base_norm'],base_task=float(r['raw'].norm()),
            aux=float(r['grad'].norm()),loss=r['diag']['loss'] if i else 0,task_grad=float(r['total'].norm()),step=cc(r['after'],r['entry']),
            vs_off=cc(r['after'],z['after']),d_m=cc(r['m'],z['m']),d_v=cc(r['v'],z['v']),changed=changed))
        if i:assert result[-1]['vs_off']>0
    d=cc(v[1]['after'],v[2]['after'])
    assert d>0
    for r in result:print({k:v for k,v in r.items() if k!='changed'})
    print('B0 vs B1',d)
    Path('logs/first.json').write_text(json.dumps(dict(results=result,b0_b1=d),indent=2))

def res():
    s=[read(f'{i}/pilot_01/common/checkpoints/resume.pt') for i in ('S','B1')]
    assert s[0]['gradient_updates']==s[1]['gradient_updates']==32
    for k in ['model','policy_optimizer','optimizer','scale','learner','simulator','collector','rng','replay']:
        check_equal(s[0][k],s[1][k],k)
        print('identical',k)
    check_equal(s[0]['readout']['params'],s[1]['readout']['params'])
    for k in ['q','c','rng']:check_equal(s[0]['extra19'][k],s[1]['extra19'][k],k)
    print('RESUME_OK')
def history():
    for k in [0,5000]:
        a,b=[read(f'{i}/pilot_01/common/checkpoints/step-{k:08d}.pt') for i in ('Off','../pilot_18')]
        for key in ['model','scale','learner','last_metrics','pid_readings']:
            check_equal(a[key],b[key],key)
        check_equal(a['readout']['params'],b['readout']['params'],'readout')
        print('MATCH',k)
    f='pilot_01/common/logs/samples.jsonl'
    t=Path('Off',f).read_text()
    assert len(t.splitlines())==2 and Path('../pilot_18',f).read_text().startswith(t)
    print('HISTORY_OK')
def cfirst():
    l,r=[read(a+'/update10001.pt') for a in ['C0','C1']]
    for k in ('entry','batch','base_norm','rng'):check_equal(l[k],r[k],k)
    for k in ('cmaps','ce','flip','same','g_delta','pairs','flips','mids','episodes'):check_equal(l['diag'][k],r['diag'][k],k)
    changed=[k for k,t in r['model'].items() if torch.is_tensor(t) and not torch.equal(t,l['model'][k])]
    assert all(k.startswith(('task_values.','target_task_values.','_pi.')) for k in changed),changed
    diff=dict(**{k:cc(l[k],r[k]) for k in ['grad','m','v','after']},changed=changed)
    if r['diag']['g_delta']>0:assert diff['after']>0 and diff['grad']>0
    print('C_FIRST',diff['grad'],diff['after'])
    Path('logs/cfirst.json').write_text(json.dumps(dict(diff=diff,C0=l['diag'],C1=r['diag']),indent=2))
for action in sys.argv[1:]:globals()[action]()
