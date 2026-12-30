"""Independent log re-count, no training imports, GPU access, or shared state writes."""
from pathlib import Path
from collections import Counter, defaultdict
import hashlib,json,math,sys,csv
D=Path(__file__).resolve().parent
J=(D/'job' if (D/'job').is_dir() else D.parent)
def read(p):return json.loads((J/p).read_text(encoding='utf8'))
def rows(p):
 with (J/'logs'/p).open(encoding='utf8') as f:
    for line in f:yield json.loads(line)
def sha(p):return hashlib.sha256((J/p).read_bytes()).hexdigest()
def winners(base,allrows):
 good=defaultdict(list)
 for row in allrows:
    m=row['m'];x=base[m];a=x['y'];b=row['y']
    assert row['ids']==x['ids'] and len(b)==len(a) and not set(b)-{0,1,2,3}
    ids=row['changed']
    if not ids or set(ids)!=set(row['cars']) or any(b[i] for i in ids):continue
    if any((u==0 and v!=0) or (u in [0,3] and v in [1,2]) for u,v in zip(a,b)):continue
    if b.count(0)>a.count(0):good[m].append((a.count(0)-b.count(0),len(ids),row['frames'],str(row['idx'])))
 return {m:int(min(r)[-1]) for m,r in good.items()}
def audit(stop,start=0):
 rid=(J/'run_id').read_text().strip();assert rid=='P32v2-20261229-seed1'
 ck=read('ck/latest.json')
 assert start%1000==stop%1000==0 and start<stop<=ck['k']<=350000
 proof=read('proof/zero.json');assert proof['optimizer_states']==[0,0] and proof['k']==0 and proof['world']==10000
 snapshots={0:proof['actor']}
 for q in rows('checkpoints.jsonl'):
    if q['k']>stop:break
    snapshots[q['k']]=q['actor']
    assert q['world']==10000+16*((q['k']+15)//16) and q['cursor']==q['k']%16
    assert all(q['k']==q['clock'][v] for v in ('main3','det3','base_applied','entropy_calls'))
 legal=set(json.loads((D/'rosters/legal.json').read_text())['train'])
 legal-=set(json.loads((D/'watch.json').read_text()))
 assert len(legal)==5428
 perf=Counter();outputs=[];ids=set();sched={};conversion=Counter()
 stream=rows('steps.jsonl')
 # Seek to a known byte boundary on server for incremental checks.
 if start:
    record=next(r for r in rows('checkpoints.jsonl') if r['k']==start)
    def suffix():
        with (J/'logs/steps.jsonl').open('rb') as f:
            f.seek(record['offsets']['steps.jsonl'])
            for line in f:yield json.loads(line)
    stream=suffix()
 for b in rows('summary.jsonl'):
    if b['k']<=start:continue
    if b['k']>stop:break
    k=b['k']-1000
    f='packet/'+str(k)
    m=read(f+'.json');d=read(f+'.audit')
    assert sha(f+'.audit')==m['audit'] and m['actor']==snapshots[k] and m['run']==d['run']==rid
    assert d['k']==m['k']==k and m['ledger']==dict(base=96,search=288,role=72,release=144)
    trials=d['ids'];assert Counter(x['kind'] for x in trials)==m['ledger'] and all(r['idx']==i for i,r in enumerate(trials))
    assert len(m['donors'])==min(k//1000,3) and len(set(m['donors']))==len(m['donors'])
    assert all(k>t and t%1000==0 and t in snapshots for t in m['donors'])
    assert set(m['donors'])>={k-lag for lag in [10000,50000,100000] if lag<=k}
    base={u['m']:u for u in trials if u['kind']=='base'}
    assert len(base)==96 and set(base)<=legal and len(set(m['maps']))==24
    assert sum(base[i]['group']=='rotate' for i in m['maps'])>=6
    ids.update(base)
    selected=winners(base,trials[96:])
    assert selected=={r['m']:r['winner'] for r in d['labels']}
    assert len(d['roles'])==24
    for r in d['roles']:
        o,x,y,z=[trials[i] for i in r['idx']]
        assert o['kind']=='base' and x['cars']==[r['i']] and y['cars']==[r['j']] and z['cars']==[r['i'],r['j']]
        assert all(x[i]==y[i]==z[i] for i in ['src','start','end','delta','m','ids'])
    for w in d['cuts']:
        a,z=[trials[i] for i in w['idx']];i=w['i'];t=w['t']
        assert a['m']==z['m']==w['m'] and z['src']=='C' and z['cars']==[i] and z['end']==t+3
        if a['kind']!='base':assert a['end']==t and all(a[n]==z[n] for n in ('src','delta','start','cars'))
        assert [a['y'][i],z['y'][i]]==w['y'] and w['full']==(min(a['T'][i],z['T'][i])>=t+3)
    flips=[u for u in d['cuts'] if u['full'] and ((u['y'][0]==0)!=(u['y'][1]==0))]
    assert len(flips)==m['flips']
    assert b['flips']==32*sum(not u['reserved'] for u in flips)
    assert len(d['chosen'])<=8 and len(d['follow'])<=24
    for v in d['chosen']:
        for gap in (1000,3000,10000):sched[v['m'],k,gap]=k+gap
    for v in d['follow']:
        assert v['check']==v['k']+v['gap']==k and base[v['m']]['y']==v['y']
        assert v['target']==all(v['y'][i]==0 for i in v['new'])
        assert v['peers']==all(v['y'][i]==0 for i in v['old'])
        if v['k']>=start:assert sched.pop((v['m'],v['k'],v['gap']))==k
    assert max(b['max_reuse'].values())<=32
    assert b['independent']['pair']==sum(not r['reserved'] for r in d['cuts'])
    assert b['teachers']==32*len(selected)
    count=Counter()
    for s in range(k+1,k+1001):
        r=next(stream)
        assert r['step']==s and r['packet_start']==k and r['base_applied']==r['entropy_calls']==r['main3']==r['det3']==1
        assert all(math.isfinite(x) for x in r.values() if isinstance(x,float))
        assert r['lr']==(.0003 if s<=330000 else .0001)
        assert r['pair_n']+r['single_n']<=16 and r['groups']<=8 and r['anchor_states']<=32
        for tg,cap in [('S3',.15),('G',.30),('EG',.10)]:
            assert 0<=r[tg+'_scale']<=1 and r[tg+'_grad']<=cap*r[tg+'_main']+1e-6
            if r[tg+'_raw'] and r[tg+'_scale']<.999999:count[tg+'_capped']+=1
        for v in ('enc','head'):
            assert r[v+'_pull']<=.5001*r[v+'_step']+1e-6
        for t in ['branch_F_grad','S3_added','partner_grad','road_grad','tail_grad','G_added','EG_grad','enc_pull','head_pull','enc_step','head_step','anchor_act','critical_states','Rcrit','rank_signal','teachers','joint','groups']:
            count[t+'_steps']+=int(r[t]>0)
        for t in ['S3','G','EG']:
            count[t+'_conflict']+=int(r[t+'_cos']<0 and r[t+'_grad']>0)
        count['pull_improved']+=int(r['proposed']>r['final'] and r['head_pull']>0)
        count['hold_worse']+=int(r['final']>r['old'])
        count['both_updated']+=int(min(r['head_step'],r['enc_step'])>0)
    for key in count.keys() & b.keys():assert count[key]==b[key],(k,key,b[key],count[key])
    outputs.append(dict(k=k+1000,**count))
    perf.update(count);perf.update(packets=1,rollouts=len(trials),winners=len(selected),roles_joint=sum(x['case']=='joint' for x in d['roles']))
 assert len(outputs)==(stop-start)//1000 and not [p for p,v in sched.items() if v<stop]
 print(json.dumps(dict(start=start,end=stop,reviewed_maps=len(ids),**perf)))
 if J!=D/'job':
    with (J/'tables/independent.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=outputs[0]);w.writeheader();w.writerows(outputs)
if __name__=='__main__':audit(*map(int,sys.argv[1:]))
