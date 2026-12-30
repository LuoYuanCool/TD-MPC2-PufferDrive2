"""Resume at per-case granularity. Fail closed on absent splits or skipped ego."""
import os, csv, json, argparse, multiprocessing as mp, time, fcntl, math, hashlib
from pathlib import Path
import torch,numpy as np
from evaluate import A,U,B,one,TRAFFIC,NAMES,sha
def job(q):
    suite,split,start,stop,tt=q
    root=A/suite
    out=A/'results'/suite/'pilot29'/split/('batchtest/' if suite=='smoke' else '')/f'part_{start}_{stop}'
    one(tt,root,split,out,range(start,stop))
def check(suite):
    if suite=='official':
        v=json.loads((A/suite/'verified.json').read_text())
        assert v['pairs']==2000
        for split,name in NAMES.items():
            ref=U/f'pufferlib/resources/splits/{name}.csv'
            root=A/suite/split
            assert sha(root/'manifest.csv')==sha(ref)==v['manifests'][split]
            provenance=json.loads((root/'provenance.json').read_text())
            assert len(provenance)==1000
            for i,r in enumerate(provenance):
                assert r['new_filename']==f'map_{i:06d}.bin' and sha(root/r['new_filename'])==r['sha']
                assert r['abs_error']<=1.1e-6
    if os.environ.get('BB_FAST')=='1':
        checked=json.loads((B/'cache_equivalence.json').read_text())
        assert all(checked[t]['cases']==3 for t in TRAFFIC)
        if suite=='official':
            check_live=json.loads((B/'official_cache_check.json').read_text())
            assert {(v['split'],v['traffic'],v['verified']) for v in check_live}=={(s,t,2) for s in NAMES for t in TRAFFIC}
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('suite',choices=['official','supplement','overlap','smoke'])
    ap.add_argument('--workers',type=int,default=8)
    ap.add_argument('--chunk',type=int,default=125)
    ap.add_argument('--ref',action='store_true')
    args=ap.parse_args()
    os.environ['BB_FAST']='0' if args.ref else '1'
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    target=A/'results'/args.suite/'pilot29'
    target.mkdir(exist_ok=True,parents=True)
    lock=(target/'run.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX)
    check(args.suite)
    tasks=[]
    for split in (['pufferinter'] if args.suite=='smoke' else NAMES):
        rows=list(csv.DictReader((A/args.suite/split/'manifest.csv').open()))
        n=3 if args.suite=='smoke' else len(rows)
        for start in range(0,n,args.chunk):
            for tt in ('smart','idm','expert','ppo','conditioned_aggr','conditioned_normal','conditioned_caut','conditioned_mix'):
                tasks.append((args.suite,split,start,min(start+args.chunk,n),tt))
    if args.suite=='smoke':tasks=[a for a in tasks if a[-1] in ('idm','expert')]
    if args.suite=='official':
        # Start the longer SMART rollouts early so the last workers do not idle.
        long=[v for v in tasks if v[-1]=='smart']
        other=[v for v in tasks if v[-1]!='smart']
        tasks=[]
        for i,v in enumerate(long):
            tasks.extend([v,*other[2*i:2*i+2]])
        tasks.extend(other[2*len(long):])
        assert len(set(tasks))==len(tasks)==16*math.ceil(1000/args.chunk)
    info=dict(suite=args.suite,workers=args.workers,chunk=args.chunk,cached=not args.ref,tasks=tasks,created=time.time())
    if (target/'plan.json').is_file():
        plan=json.loads((target/'plan.json').read_text())
        if plan['chunk']!=args.chunk or plan['cached']==args.ref:
            raise ValueError('mismatched chunk or caching mode for existing run')
    else:(target/'plan.json').write_text(json.dumps(info,indent=1))
    with mp.get_context('fork').Pool(args.workers,maxtasksperchild=4) as pool:
        for n,_ in enumerate(pool.imap_unordered(job,tasks),1):print('shards completed',n,len(tasks),flush=True)
    print('all parts complete',flush=True)
if __name__=='__main__':main()
