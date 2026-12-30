"""Independent read-only check of committed intervals. Never reads scores for model choice."""
from sim24 import *
from eval24 import live
import audit20,statistics
from plan24 import transport
from control24 import sealed
D=Path('fast/pairs')
@torch.no_grad()
def actions(k,version):
    # No extra world steps. All complete saved F(0) successes at that version.
    st=live(k) if k>100000 else with_plan(get('fast/parent.pt'))
    assert digest(st)==version
    init(st,True)
    p=get(D/f'{k}.paths.pt')
    n=sum(r['T'] for r in p.values())
    x=np.concatenate([r['x'] for r in p.values()])
    aa=np.concatenate([r['a'] for r in p.values()])
    z=torch.cat([s.encode(v) for v in np.array_split(x,math.ceil(n/256))])
    d=s.plan(z)[0]
    b=s.oldpi24(z,s.m)
    y=transport(b,d);a=y.numpy()
    flip=[]
    for r in p.values():
        verifytraj(r)
        flip.append(r['a'][1:]*r['a'][:-1]<-.81)
    f=np.concatenate(flip)
    return dict(k=k,maps=len(p),frames=n,near_sat=(abs(aa)>=.999).sum(0).tolist(),limit=(abs(aa)==1).sum(0).tolist(),strong_reversals=f.sum(0).tolist(),transitions=len(f),abs_d=d.abs().mean(0).tolist(),abs_action=(y-b).abs().mean(0).tolist(),readout_changes=((y-b).abs()>1.e-6).sum(0).tolist(),cpu_width_maxdiff=np.max(abs(a-aa),axis=0).tolist())
def check(k):
    p=json.loads((root/f'P24C/data/{k}.json').read_text())
    meta=rd(D/f'{k}.done.json');info=rd(D/f'{k}.json')
    c=audit20.cycle(k,p['rows'],info,'B')
    assert all(c[g]==p['audit'][g] for g in ['steps','keep_pi','keep_enc','ordinary','windows'])
    assert meta['queries']<=min(144,max(0,696-meta['base']))
    seq=rows(D/f'{k}.seq.csv')
    legal=set(rd('rosters/legal.json')['train'])
    seen=set();events=defaultdict(list)
    for v in seq:
        m=int(v['map_id'])
        assert m in legal and all(str(t)==v[j] for j,t in ident(m).items())
        events[int(v['step'])].append(v)
        seen.add(m)
    if isinstance(p['audit']['maps'],int):
        assert k<104000 and len(seen)==p['audit']['maps']
    else:assert p['audit']['maps']==c['maps'] and p['audit']['plan_maps']==len(seen)
    exposures=Counter(int(v['map_id']) for v in seq)
    assert max(exposures.values())<=4 and len(seen)==meta['unique']
    mon=rd(D/f'{k}.monitor.json')
    assert all(v['map_id'] in legal for v in mon['forks'])
    assert all(set(t['sources'])<=legal for t in mon['retrieval'])
    assert not any(m not in legal for r in p['rows'] for m in r.get('keep_maps',[])+r.get('ce_maps',[]))
    assert all(m in legal for a in c['maps'].values() for m in a)
    log=[r for r in p['rows'] if r.get('slot24')]
    assert [r['step'] for r in log]==list(range(k+1+(-k)%16,k+1001,16))==list(events)
    for r in log:
        step=r['step'];g=events[step]
        assert r['maps24']==[int(t['map_id']) for t in g] and len(set(r['maps24']))==8
        assert r['future24']==sum(int(t['future']) for t in g)
        assert r['plan_step']==step-100000 and r['seq_version']==meta['version']
        a=r['axis']
        eps=max(1.e-9,r['plan_noise']*5)
        for j in a:
            assert 0<=j['post']<=.1*r['pi_base']/math.sqrt(2.)+1.e-6
        assert r['effective']==bool(r['future24'] and r['plan_effect']>eps and all(j['post']>0 and j['effect']>eps for j in a))
        assert r['act_effective']==(r['effective'] and max(r['act_max'])>1.e-6)
    eff=[r['step'] for r in log if r['effective']]
    v=dict(k=k,opportunities=len(log),effective=len(eff),first=eff[0],last=eff[-1],gap=max(np.diff(eff).tolist()),action=sum(r['act_effective'] for r in log),both_action=sum(min(r['act_max'])>1.e-6 for r in log),both_gate=sum(all(a['gate']>0 for a in r['axis']) for r in log),maps=len(seen),future=sum(r['future24'] for r in log),ordinary=c['ordinary'],rank=len(c['steps']),keep_enc=c['keep_enc'],keep_pi=c['keep_pi'],adam_noise=max(r['plan_noise'] for r in log),impact=statistics.median(r['plan_effect'] for r in log),packet_hash=sha(D/f'{k}.pt'),report_hash=sha(root/f'P24C/data/{k}.json'))
    assert v['effective']>=56 and v['gap']<=64 and v['both_gate']>0
    return v,actions(k,meta['version'])
def followup(k):
    f=Path(f'tables/search_f0_{k}.csv')
    if f.exists():return
    picked=[int(v['map_id']) for v in rows('tables/search_screen.csv') if v['selected']=='1']
    assert 2*len(picked)+rd('evidence/search.json')['count']<=1300
    init(live(k),True)
    h=drive([sample(m) for m in picked])
    s.table(f,[dict(**ident(r['m']),k=k,y=r['y'],steps=r['T'],hash=r['hash']) for r in h])
if __name__=='__main__':
    l=lock('verify')
    freeze('verify',['verify24.py','sim24.py','audit20.py'])
    totals=[];metrics=[]
    for k in range(100000,140000,1000):
        while rd('evidence/latest.json')['step']<k+1000:
            if Path('evidence/stop.json').exists():sys.exit()
            time.sleep(5)
        dest=Path(f'evidence/audit_{k}.json')
        if not dest.exists():
            v,u=check(k)
            write(dest,dict(audit=v,actual=u))
        ref=rd(dest)
        totals.append(ref['audit']);metrics.append(ref['actual'])
        if k+1000 in (120000,140000):followup(k+1000)
        s.table(Path('tables/independent.csv'),totals)
        s.table(Path('tables/action_monitor.csv'),metrics)
        print(k+1000,'checks',sum(m['effective'] for m in totals),'acts',sum(m['action'] for m in totals),flush=True)
    assert sum(v['opportunities'] for v in totals)==2500 and all(b['first']-a['last']<=64 for a,b in zip(totals,totals[1:]))
    write('evidence/validity.json',dict(run=RUN,end=140000,valid=True,opportunities=2500,effective=sum(v['effective'] for v in totals),action=sum(v['action'] for v in totals),ranking=sum(v['rank'] for v in totals),monitor=sha('tables/action_monitor.csv'),audit=sha('tables/independent.csv')))
