"""Diagnostic, CPU only. Compare rolling averages of complete E+pi parameters, vs actions on the actual observation. No model writes."""
import csv,os,sys,io,contextlib,torch,numpy as np,multiprocessing as mp
from pathlib import Path
with contextlib.redirect_stdout(sys.stderr):
    import collect17 as s,eval_cache
    from locate import find
    from cohorts17 import read,key
    torch.set_num_threads(1)
    s.enforce_strict_fp32(s.EVAL_SEED,label='frozen21')
    s.device='cpu'
    eval_cache.use(s)
    maps=read(s.ROOT/'eval/rosters/dev.csv')
    assert list(map(key,maps))==[key(s.roster[i]) for i in s.dev]
oldpi=s.pi
oldenc=s.encode

def measure(a,k,mode):
    s.encode,s.pi=oldenc,oldpi
    def load(j):
        fn=find(a if j>100000 else 'D20',j)
        ck=torch.load(fn,map_location='cpu',mmap=True,weights_only=True)
        assert ck['gradient_updates']==j
        return {n:v for n,v in ck['model'].items() if n.startswith(('_pi.','_encoder.'))}
    def ins(w):
        env=s.environment(maps[:1],s.TROOT)
        try:return s.install(w,env.envs[0]),s.net
        finally:env.close()
    ms=[load(j) for j in ([k-20000,k-10000,k] if mode=="param" else [k])]
    if mode=='param':
        c={n:(torch.stack([m[n] for m in ms]).mean(0) if v.is_floating_point() else v) for n,v in ms[0].items()}
        w=ins(c)[0]
    elif mode=='raw':
        w=ins(ms[-1])[0]
    else:
        pairs=[ins(m) for m in ms]
        def joined(x):
            out=[]
            for m,net in pairs:
                s.m,s.net=m,net
                out.append(oldpi(oldenc(x),m))
            return torch.stack(out).mean(0)
        s.encode=joined
        s.pi=lambda a,m:a
        w=None
    ret=[]
    for i in range(0,len(maps),48):
        part=maps[i:i+48]
        y,n=s.rollout(part,s.TROOT,w)
        ret.extend([a,k,mode,*key(r),int(j),int(u)] for r,j,u in zip(part,y,n))
    return ret
from cohorts17 import digest,write
from panel22 import install,raw,ids,split
from worker import drive,sample,torchload,root
import json,time
def question(a,k,d):
    s.TROOT=str(root/'cache/uniform')
    install(a if k>100000 else 'D20',k)
    p=torchload(root/'bulk/panel.pt')
    base=drive([sample(m) for m in ids]);jobs=[];q=[]
    for m in ids:
        r=p[m];row=r['row'];t=row['t']
        if row['group'] in ('ordinary','saturated'):
            x=np.vstack([r['prefix'],r['target']])
            jobs.extend((sample(m,0,t,'prefix',r['prefix']),sample(m,0,t+1,'teach',x),sample(m,0,t+1,'parent',np.vstack((r['prefix'],np.tanh(np.array([row['u'],row['steer']],'f')))))))
            q.append(m)
    re=drive(jobs)
    labels={}
    for i,m in enumerate(q):
        q1,q2,q3=re[3*i:3*i+3]
        t=p[m]['row']['t']
        assert all(np.array_equal(r['x'][t],p[m]['x']) for r in (q1,q2,q3))
        labels[m]=dict(release=q1['y'],teach=q2['y'],old=q3['y'])
    rows=[]
    for r,m in zip(base,ids):
        z=p[m];u=raw(z['x'][None])[0];a0=u[:2].tanh()
        rows.append(dict(**z['row'],k=k,raw_u=float(u[0]),raw_s=float(u[1]),a=float(a0[0]),s=float(a0[1]),eu=float(abs(a0[0]-z['target'][0])),es=float(abs(a0[1]-z['target'][1])),y=r['y'],steps=r['T'],key=r['hash'],**labels.get(m,dict(release=-1,teach=-1,old=-1))))
    d.mkdir(exist_ok=True,parents=True)
    write(d/f'{k}.csv',rows)
    return dict(jobs=len(base)+len(re),steps=sum(r['T'] for r in base+re))
def evaluate(a,k,mode,pool):
    global maps
    d=root/'scores'/pool/a/mode;d.mkdir(parents=True,exist_ok=True)
    target=d/f'{k}.csv';done=d/f'{k}.json'
    files=[find(a if j>100000 else 'D20',j) for j in ([k-20000,k-10000,k] if mode=='param' else [k])]
    if done.exists():
        proof=json.loads(done.read_text())
        assert proof['csv']==digest(target) and proof['weights']==[digest(f) for f in files]
        return
    start=time.monotonic()
    if mode=='panel':cost=question(a,k,d)
    else:
        s.TROOT=str(root/'cache/eval')
        if pool!='dev':maps=[s.roster[m] for m in split[pool]]
        vals=measure(a,k,mode)
        rr=[dict(zip('arm k mode map_id scenario_id track_id y steps'.split(),r)) for r in vals]
        assert len(rr)==len(set(key(r) for r in rr))==len(maps)
        write(target,rr)
        cost=dict(jobs=len(rr),steps=sum(r['steps'] for r in rr))
    ys=np.bincount([int(r['y']) for r in read(target)],minlength=4).tolist()
    info=dict(arm=a,k=k,mode=mode,pool=pool,counts=ys,csv=digest(target),weights=[digest(f) for f in files],seconds=time.monotonic()-start,**cost)
    s.dump(done,info)
    print('EVAL',a,k,mode,pool,ys,flush=True)
if __name__=='__main__':
    a=sys.argv[1];k=int(sys.argv[2]);pool=sys.argv[3]
    if pool=='confirm':assert Path('evidence/confirm_allowed.json').is_file()
    for mode in sys.argv[4:]:evaluate(a,k,mode,pool)
