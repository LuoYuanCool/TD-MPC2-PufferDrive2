"""Isolated deterministic WOMD fork service. No learner, no train RNG, no test feedback."""
import sys,os,time,hashlib,json,math
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
import torch
import collect17 as s
from cohorts17 import initial
root=Path(__file__).resolve().parent

def torchload(p):
    return torch.load(p,weights_only=False,map_location='cpu',mmap=True)

def hasher(*xx):
    h=hashlib.sha256()
    for x in xx:h.update(np.ascontiguousarray(x).tobytes())
    return h.hexdigest()

def sample(m,t=0,L=0,how='auto',action=None):
    return dict(m=int(m),t=int(t),L=int(L),how=how,action=action)
def yes(r):return r['y']==0
def eq(a,b):
    return a['T']==b['T'] and a['y']==b['y'] and a['hash']==b['hash']
def angle(m):
    z=initial(Path(s.TROOT),m)
    assert (z['track_id'],z['scenario_id'])==(int(s.roster[m]['track_id']),s.roster[m]['scenario_id'])
    return z['initial_distance'],z['bearing_deg']

@torch.inference_mode()
def drive(jobs):
    # Fixed-width CPU actor, so changing the fork batch cannot change its GEMM layout.
    result=[]
    for start in range(0,len(jobs),32):
        js=jobs[start:start+32];n=len(js)
        env=s.environment([s.roster[j['m']] for j in js],s.TROOT)
        end=np.zeros(n,int);y=np.full(n,-1,int)
        P=np.zeros((n,90,2),'f');X=np.zeros((n,90,1126),'f');A=np.zeros((n,90,2),'f')
        inp=np.zeros((32,1126),'f')
        try:
            for t in range(90):
                live=y<0
                if not live.any():break
                x=env.actor_observations()[:,0]
                X[live,t]=x[live]
                inp[:n]=x
                a=np.zeros((n,env.cap,2),'f')
                a[:,0]=s.pi(s.encode(inp),s.m).numpy()[:n]
                P[live,t]=a[live,0]
                for i,j in enumerate(js):
                    h=t-j['t']
                    if live[i] and 0<=h<j['L']:
                        d=j['action']
                        v=d if d.ndim==1 else d[h]
                        if j['how']=='near':a[i,0]=np.clip(a[i,0]+v,-1,1)
                        elif j['how']=='mix':a[i,0]=.9*v+.1*a[i,0]
                        else:a[i,0]=v
                A[live,t]=a[live,0]
                u=env.step_all_agents(a,live);hit=u['events'][:,0]
                done=live&((hit>0)|u['terminated'][:,0].astype(bool)|u['truncated'][:,0].astype(bool))
                y[done]=np.where(hit[done]>0,hit[done],np.where(u['reached'][done,0],0,3))
                end[done]=t+1
            assert (end>0).all()
            for i,j in enumerate(js):
                T=int(end[i]);x=X[i,:T].copy();a=A[i,:T].copy()
                assert np.isfinite(x).all() and np.max(np.abs(a))<=1
                result.append(dict(pi=P[i,:T].copy(),m=j['m'],x=x,a=a,T=T,y=int(y[i]),hash=hasher(x,a),t=j['t'],how=j['how'],L=j['L']))
        finally:env.close()
    return result


os.chdir(root)
from plan24 import install_cpu,policy_state,newplan,digest,RUN
from prepare24 import rd,rows,get,save,write,sha,verifytraj,layer
from control24 import freeze,lock
from worker22 import Cycle
def init(state,planned):
    s.enforce_strict_fp32(s.EVAL_SEED,label='WOMD24')
    torch.set_num_threads(1);s.device='cpu'
    s.TROOT=str(root/'cache/maps')
    assert (Path(s.TROOT)/'ready').exists()
    return install_cpu(s,state,planned)
def ident(m):return dict(map_id=m,scenario_id=s.roster[m]['scenario_id'],track_id=int(s.roster[m]['track_id']))
def scope():
    h=rd('rosters/legal.json')
    reg=rows('rosters/split.csv')
    for r in reg:
        z=ident(int(r['map_id']));assert r['scenario_id']==z['scenario_id'] and z['track_id']==int(r['track_id'])
    return h
def with_plan(old):
    return dict(old,**{'_plan.'+k:v for k,v in newplan().state_dict().items()})
def ev(pool,arm,k,st,planned,mode='raw',check=False):
    if pool=='confirm':assert Path('evidence/final_lock.json').exists()
    rows0=rd('rosters/probe.json')['roster'] if pool=='probe' else [ident(m) for m in rd('split.json')[pool]]
    assert len(rows0)==(768 if pool=='dev' else 512)
    ids=[r['map_id'] for r in rows0];assert len(set(ids))==len(ids)
    if pool=='dev':assert ids==s.dev
    for r in rows0:assert all(r[a]==b for a,b in ident(r['map_id']).items())
    d=root/('counts' if mode=='raw' else 'comparisons')/pool/arm
    d.mkdir(exist_ok=True,parents=True);f=d/f'{k}.csv';meta=d/f'{k}.json';v=digest(st)
    if meta.exists() and not check:
        info=rd(meta);assert info['version']==v and info['hash']==sha(f);return info
    w=init(st,planned);t=time.monotonic();out=[]
    for i in range(0,len(ids),48):
        sub=rows0[i:i+48];yy,tt=s.rollout(sub,s.TROOT,w)
        out.extend(dict(arm=arm,k=k,mode=mode,**ident(r['map_id']),y=int(y),steps=int(n)) for r,y,n in zip(sub,yy,tt,strict=True))
    ys=np.bincount([r['y'] for r in out],minlength=4).tolist()
    if check:
        assert rows(f)==[{a:str(b) for a,b in r.items()} for r in out]
    else:s.table(f,out)
    info=dict(run=RUN,pool=pool,arm=arm,k=k,mode=mode,version=v,hash=sha(f),y=ys,n=len(ids),steps=sum(r['steps'] for r in out),seconds=time.monotonic()-t,checked=check)
    write(meta if not check else d/f'{k}.repeat.json',info)
    print('EVAL',pool,arm,k,ys,time.ctime(),flush=True);return info
def full(m,a,how='help',t=0):return sample(m,t,len(a),how,np.array(a,'f'))
def changes(r):return int((np.linalg.norm(r['a']-r['pi'],axis=1)>1.e-6).sum())
def same(b,r,q):
    assert min(b['T'],r['T'])>q and np.array_equal(b['x'][:q+1],r['x'][:q+1]) and np.array_equal(b['a'][:q],r['a'][:q])
def wire():
    workerlock=lock('wire')
    freeze('wire',['sim24.py','plan24.py','collect17.py','worker22.py'])
    p=get('fast/parent.pt');assert digest(p)==rd('evidence/point.json')['sha']
    ids=scope()['wire'];init(p,False)
    b=drive(list(map(sample,ids)))
    plus=with_plan(p);init(plus,True)
    r=drive(list(map(sample,ids)))
    assert all(eq(u,v) for u,v in zip(b,r))
    with torch.no_grad():
        plus['_plan.read.0.weight'].fill_(.04);plus['_plan.read.1.weight'].fill_(-.08)
        init(plus,True);u=drive(list(map(sample,ids)))
        assert any(not eq(v,w) for v,w in zip(u,r))
        f=np.stack([z['x'][0] for z in b]);save('fast/wire.pt',dict(x=f,old=np.stack([z['a'][0] for z in b]),new=np.stack([z['a'][0] for z in u])))
    info=dict(wire=ids,old=[v['hash'] for v in b],new=[v['hash'] for v in u],n=24,frames=sum(v['T'] for v in b+r+u))
    write('evidence/cpu.json',info)
    for pool,goal in [('dev',[646,108,14]),('diagnostic',[411,85,16])]:
        y=ev(pool,'P24C',100000,with_plan(p),True)['y'];assert [y[0],sum(y[1:3]),y[3]]==goal
    print('WIRE_OK')
if __name__=='__main__':wire()
