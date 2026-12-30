"""Read-only comparison of two fully locked 16k exports, one training seed per candidate.
Use only after final model selection. Does not launch a simulator or touch source CSVs.
"""
import argparse,csv,json,math,hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
Z=Path(__file__).resolve().parent
base=Z.parent/'storage/results/official/pilot29/episodes.csv'
cfg=json.loads((Z/'study.json').read_text())['comparison']
def read(p):
    dd={}
    with p.open(encoding='utf8',newline='') as f:
        for r in csv.DictReader(f):
            g,c,a,o,b,e=[int(r[k]) for k in ('goal','collision','at_fault','offroad','pass_gate','no_terminal_event')]
            scores=[float(r[k]) for k in ('comfort','alignment','centering')]
            n=int(r['steps'])
            if not all(v in (0,1) for v in [g,c,a,o,b,e]) or not (a<=c and 1<=n<=90 and e==int(not (g or c or o)) and b==g*(1-a)*(1-o)):
                raise ValueError('Inconsistent event or gate')
            score=b*sum(k*v for k,v in zip([20,50,30],scores))
            if not all(0<=v<=1 for v in scores) or not math.isclose(score,float(r['score']),abs_tol=1.e-7,rel_tol=0):
                raise ValueError('Inconsistent score')
            key=tuple(r[k] for k in ('split','traffic','scenario_id','track_id','ego_agent_idx','case_id','source_map'))
            if key in dd:raise ValueError('Duplicate task and traffic')
            dd[key]=(score,b*100,a*100,c*100,o*100,100*e*(n==90),100*e*(n==1))
    return dd
cols=['score','gate_pp','AF_pp','collision_pp','offroad_pp','noevent90_pp','noevent1_pp']
def compare(ref,cand):
    if cand.keys()!=ref.keys() or len(ref)!=16000:raise ValueError('Mismatched or incomplete panel')
    ans={}
    for split in ('Interactive1k','Random1k'):
        keys=sorted(k for k in ref if k[0]==split)
        if len(keys)!=8000:raise ValueError('Wrong split length')
        old=np.array([ref[k] for k in keys]);new=np.array([cand[k] for k in keys]);delta=new-old
        clusters=defaultdict(list);traffic=defaultdict(list)
        for i,k in enumerate(keys):
            clusters[k[2]].append(i);traffic[k[1]].append(i)
        assert len(traffic)==8 and all(len(t)==1000 for t in traffic.values())
        units=np.array([[len(ii),*delta[ii].sum(axis=0)] for ii in clusters.values()])
        rng=np.random.default_rng(cfg['seed'])
        draws=[]
        for j in range(0,cfg['reps'],100):
            v=units[rng.integers(len(units),size=(min(100,cfg['reps']-j),len(units)))].sum(1)
            draws.append(v[:,1:]/v[:,:1])
        lo,hi=np.quantile(np.vstack(draws),[.025,.975],axis=0)
        def breakdown(ii):
            x=old[ii,1]>0;y=new[ii,1]>0;d=delta[ii,0]
            def w(mask):return float(d[mask].sum()/len(ii))
            return dict(n=len(ii),from_score=float(old[ii,0].mean()),to_score=float(new[ii,0].mean()),
               delta=float(d.mean()),won=int((y&~x).sum()),lost=int((x&~y).sum()),
               kept_pct=float((x&y).sum()/x.sum()*100) if x.any() else None,
               contribution=dict(repaired=w(y&~x),lost=w(x&~y),common_quality=w(x&y)))
        ans[split]=dict(n_scenarios=len(units),all=breakdown(list(range(len(keys)))),
            delta_ci={k:[float(d),float(l),float(h)] for k,d,l,h in zip(cols,delta.mean(0),lo,hi)},
            traffic={t:breakdown(ii) for t,ii in traffic.items()})
    return ans
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('candidate',type=Path,nargs='?',help='Locked candidate episodes.csv. Omit to self-test.')
    args=ap.parse_args()
    if hashlib.sha256(base.read_bytes()).hexdigest()!=json.loads((Z/'diagnosis.json').read_text())['csv_sha256']:
        raise RuntimeError('Reference export changed')
    ref=read(base)
    if args.candidate:
        print(json.dumps(compare(ref,read(args.candidate)),indent=2,allow_nan=False))
    else:
        r=compare(ref,ref)
        for split,v in r.items():
            assert v['all']['kept_pct']==100 and v['all']['won']==v['all']['lost']==0
            assert all(x==[0.,0.,0.] for x in v['delta_ci'].values())
        cand=ref.copy()
        k=next(k for k,v in ref.items() if v[1])
        old=ref[k][0]
        cand[k]=(0,0,0,0,0,100,0)
        x=compare(ref,cand)[k[0]]['all']
        assert x['lost']==1 and math.isclose(x['delta'],-old/8000,abs_tol=1.e-9)
        print('PASS identity, clustered intervals and one controlled loss')
