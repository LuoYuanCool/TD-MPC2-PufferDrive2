import torch,sys,json,numpy as np
from pathlib import Path
from train_optim import check_equal
torch.set_num_threads(1)
def read(p):
    return torch.load(p,weights_only=False,mmap=True,map_location='cpu')
def cc(a,b):
    return float((a-b).norm())
import rolling
def first(formal=False):
    groups=['Off','A','B','D']
    if formal:groups+=['C']
    def readarm(a):
        x=a if formal or a=='Off' else 'test'+a
        return read(x+'/update1.pt')
    s={a:readarm(a) for a in groups}
    off=s['Off'];A=s['A'];B=s['B']
    report={}
    for a,x in s.items():
        for k in ('entry','batch','raw','rng','imagine'):check_equal(x[k],off[k],k)
        check_equal(x['total'],x['raw']+x['grad']+x['rank'])
        torch.testing.assert_close(x['m'],x['total']*.1,rtol=1e-5,atol=1e-8)
        torch.testing.assert_close(x['v'],x['total'].square()*.001,rtol=1e-5,atol=1e-9)
        changed=[k for k,t in x['model'].items() if torch.is_tensor(t) and not t.is_meta and not torch.equal(t,off['model'][k])]
        assert all(k.startswith(('task_values.','target_task_values.','_pi.')) for k in changed),changed
        report[a]=dict(grad=float(x['total'].norm()),ce=float(x['grad'].norm()),rank=float(x['rank'].norm()),
            adam=cc(x['after'],x['entry']),vs_off=cc(x['after'],off['after']),changed=changed,
            vs_A={k:cc(x[k],A[k]) for k in ['total','m','v','after']},diag=x['diag'])
        if a!='Off':assert report[a]['vs_off']>0
        if a in ('B','C','D'):
            assert min(report[a]['vs_A'].values())>0
            check_equal(x['reference'],A['after'],'real counterfactual')
            check_equal(x['after'],B['after'],'task')
        if formal and a in ('A','B','D'):
            q=read('test'+a+'/update1.pt')
            for k in ('entry','batch','raw','m','v','after','total','grad','rank','model','rng','imagine'):check_equal(x[k],q[k],k)
        print('FIRST',a,report[a]['vs_A'])
    target=Path('logs')/('first.json' if formal else 'testfirst.json')
    target.write_text(json.dumps(report,indent=2))
def formal():first(True)
def dfirst():
    x=read('D/update1.pt');y=read('testD/update1.pt')
    for k in ['entry','batch','raw','m','v','after','total','grad','rank','model','rng','imagine']:check_equal(x[k],y[k],k)
    assert x['diag']['impact']>0 and x['diag']['adam']==1
    print('FORMAL_D_MATCH',x['diag']['impact'])
def res():
    x,y=[read(a+'/pilot_01/common/checkpoints/resume.pt') for a in ['testD','D']]
    assert x['gradient_updates']==y['gradient_updates']==32
    for k in ['model','policy_optimizer','optimizer','scale','learner','simulator','collector','rng','replay']:
        check_equal(x[k],y[k],k);print('same',k)
    check_equal(x['readout']['params'],y['readout']['params'])
    for k in ['q','rng','last','cursor','uses','ema','count','packet']:check_equal(x['extra20'][k],y['extra20'][k],k)
    print('RESUME_OK')
def graph():
    path=Path('D/data/0.json')
    v=json.loads(path.read_text());rows=v['rows']
    a=[r for r in rows if 'ids' in r]
    assert any(r['graph'] for r in a) and any(not r['graph'] for r in a)
    assert any(r.get('empty') and r['graph'] for r in rows)
    print('GRAPH_OK',v['audit']['graph'],len(a))
def stage():
    from locate import find
    a=sys.argv[2];k=int(sys.argv[3])
    p=find(a,k);ck=read(p.parent/f'resume-{k:08d}.pt')
    assert k==ck['gradient_updates']==ck['readout']['updates']==ck['extra20']['k']==int(ck['model']['actor_update_count'])
    assert ck['extra20']['arm']==a and ck['spec']['risk_bptt']==(k>100000)
    for opt in ('optimizer','policy_optimizer'):
        assert all(int(v['step'])==k for v in ck[opt]['state'].values())
    assert all(key in ck for key in ['simulator','collector','rng','replay','learner','scale'])
    count=ck['extra20']['count']
    assert count['ce']>0 and (a=='A' or count['ranking']>=k*.012)
    if a in ('C','D'):assert count['rescue_used']>0
    if a=='D':assert count['checks']>0
    if k==350000:assert ck['ema_count']==20000 and 'ema' in ck and count['filtered_plan']>0
    gates=[]
    for edge in [0,100000,300000,310000,330000]:
        if edge>=k or a=='A':break
        c=json.loads(Path(a,'data',str(edge)+'.json').read_text())
        z=c['rows'][0];assert z['step']==edge+1 and z['impact']>0 and z['adam']==edge+1 and z['merge']==edge+1
        if edge:
            prev=json.loads(Path(a,'data',str(edge-1000)+'.json').read_text())
            assert z['step']-prev['audit']['last']<=128 and z['sha']!=prev['rows'][0]['sha']
        gates.append(z)
    info=dict(arm=a,k=k,checkpoint=str(p),gates=gates,stage=p.parent.parent.name,count=count,ema=ck.get('ema_count'),
        risk=ck['spec']['risk_bptt'],pid=ck['pid_readings'],scale=float(ck['scale']['value']),wall=ck['wall_seconds'],
        train=ck['train_seconds'],io=ck['checkpoint_seconds'])
    Path(f'logs/{a}_{k}.json').write_text(json.dumps(info,indent=2))
    print('STAGE_OK',a,k,info['stage'],count)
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
globals()[sys.argv[1]]()
