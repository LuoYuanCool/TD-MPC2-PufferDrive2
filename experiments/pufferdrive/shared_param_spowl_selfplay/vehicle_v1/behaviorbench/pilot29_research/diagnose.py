"""Read-only audit of the prior Pilot29 run. No training data or individual case outputs."""
import csv,math,hashlib,json,collections
from pathlib import Path
import numpy as np
Z=Path(__file__).resolve().parent
O=Z.parent/'storage/results/official/pilot29'
def load(path):return json.loads(path.read_text())
def count(xs):return dict(collections.Counter(xs))
def failure(row):
    q=[('pass',row['pass_gate']),('AF',row['at_fault']),('nonAF',row['collision']-row['at_fault']),('offroad',row['offroad']),('no_event_90',row['no_terminal_event']*(row['steps']==90)),('no_event_1',row['no_terminal_event']*(row['steps']==1))]
    assert all(x in [0,1] for _,x in q) and sum(x for _,x in q)==1
    return next(k for k,x in q if x)
def group(rr):
    n=len(rr)
    win=[r for r in rr if r['pass_gate']]
    p=len(win)/n
    q=np.mean([[r[k] for k in ('comfort','alignment','centering')] for r in win],axis=0)
    weights=np.array([20,50,30])
    s=np.mean([r['score'] for r in rr])
    assert abs(s-p*(weights@q))<1e-9
    col=[r for r in rr if r['collision']]
    return dict(n=n,score=s,pass_rate=p,quality=weights@q,comfort_align_center=q.tolist(),loss_gate_c_a_l=[100*(1-p),*(p*weights*(1-q))],outcomes=count(r['outcome'] for r in rr),crashes=count(r['type'] for r in col),af_crashes=count(r['type'] for r in col if r['at_fault']),af_median_step=float(np.median([r['steps'] for r in col if r['at_fault']])),crashes_step_le_5=sum(r['steps']<=5 for r in col))
def interval(clusters,seed=2913):
    # Entire original WOMD scenarios resampled, preserving each ego's 8 conditions.
    x=np.array([[len(v),*np.sum(v,axis=0)] for v in clusters.values()])
    rng=np.random.default_rng(seed);z=[]
    for _ in range(50):
        t=x[rng.integers(len(x),size=(100,len(x)))].sum(1)
        z.extend(t[:,1:]/t[:,:1])
    return dict(n_clusters=len(x),seed=seed,reps=len(z),endpoints=np.quantile(z,[.025,.975],axis=0).T.tolist())
def main():
    src=O/'episodes.csv'
    audit=load(O/'audit.json')
    report={'csv_sha256':hashlib.sha256(src.read_bytes()).hexdigest()}
    rows=list(csv.DictReader(src.open()))
    assert len(rows)==16000
    pool=set()
    for split,dir_ in [('Interactive1k','pufferinter'),('Random1k','pufferrandom')]:
        rr=[r for r in rows if r['split']==split];assert len(rr)==8000
        typ={}
        for p in sorted((O/dir_).glob('part_*/*.jsonl')):
            for line in p.open():
                e=json.loads(line)
                if e['snapshots']:
                    s,=e['snapshots']
                    key=(e['scenario'],str(e['track_id']),e['traffic'])
                    assert key not in typ
                    typ[key]=(s['collision_type'],int(s['at_fault']))
        g=collections.defaultdict(dict)
        for r in rr:
            key=(r['scenario_id'],r['track_id'])
            for k in 'steps goal collision at_fault offroad pass_gate no_terminal_event'.split():r[k]=int(r[k])
            for k in 'score comfort alignment centering'.split():r[k]=float(r[k])
            t=r['traffic']; assert t not in g[key]
            g[key][t]=r
            assert r['pass_gate']==r['goal']*(1-r['at_fault'])*(1-r['offroad'])
            q=20*r['comfort']+50*r['alignment']+30*r['centering']
            assert abs(r['score']-r['pass_gate']*q)<1e-9
            r['outcome']=failure(r)
            if r['collision']:
                r['type'],a=typ.pop(key+(t,))
                assert a==r['at_fault']
        assert len(g)==1000 and not typ and not set(g)&pool
        pool.update(g)
        names=list(next(iter(g.values())))
        assert len(names)==8 and all(set(c)==set(names) for c in g.values())
        out=group(rr)
        out['traffic']={n:group([c[n] for c in g.values()]) for n in names}
        for t in names:assert abs(out['traffic'][t]['score']-audit['scores'][split+'/'+t])<1e-9
        out['cova6']=group([r for r in rr if r['traffic'] not in ('smart','conditioned_mix')])
        out['base4']=group([r for r in rr if not r['traffic'].startswith('conditioned')])
        out['style4']=group([r for r in rr if r['traffic'].startswith('conditioned')])
        wins=lambda c:sum(r['pass_gate'] for r in c.values())
        out['wins_histogram']=count(wins(c) for c in g.values())
        out['no_event1_all8']=sum(all(r['outcome']=='no_event_1' for r in c.values()) for c in g.values())
        out['variable_gate']=sum(0<wins(c)<8 for c in g.values())
        out['failed_in_variable']=count(r['outcome'] for c in g.values() if 0<wins(c)<8 for r in c.values() if not r['pass_gate'])
        out['paired_vs_ppo']={};cl=collections.defaultdict(list)
        for t in names:
            if t=='ppo':continue
            both=[c for c in g.values() if c['ppo']['pass_gate'] and c[t]['pass_gate']]
            drop=[c for c in g.values() if c['ppo']['pass_gate']>c[t]['pass_gate']]
            rev=[c for c in g.values() if c['ppo']['pass_gate']<c[t]['pass_gate']]
            changes=[sum(c[t]['score']-c['ppo']['score'] for c in ll)/len(g) for ll in (both,drop,rev)]
            assert abs(sum(changes)-(out['traffic'][t]['score']-out['traffic']['ppo']['score']))<1e-8
            out['paired_vs_ppo'][t]=dict(both=len(both),ppo_only=len(drop),other_only=len(rev),other_failed=count(c[t]['outcome'] for c in drop),both_pass_diff_ppoonly_diff_otheronly_diff=changes)
        for (sid,_),c in g.items():
            cl[sid].append([np.mean([r['score'] for r in c.values()]),100*(0<wins(c)<8),100*(c['ppo']['pass_gate']-c['expert']['pass_gate']),c['ppo']['score']-c['expert']['score']])
        out['ci95_score_variablepct_ppo_minus_expert_gate_pp_score']=interval(cl)
        report[split]=out
        print(split,{k:v for k,v in out.items() if k not in ('traffic','base4','style4','cova6','paired_vs_ppo')})
        print(out['paired_vs_ppo']['expert'])
    (Z/'diagnosis.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
