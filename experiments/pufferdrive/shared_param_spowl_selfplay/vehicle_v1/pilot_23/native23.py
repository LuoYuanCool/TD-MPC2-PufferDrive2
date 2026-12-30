"""Isolated deterministic WOMD fork service. No learner, no train RNG, no test feedback."""
import sys,os,time,hashlib,json,math
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
import torch
import collect17 as s
import csv,fcntl,glob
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
        X=np.zeros((n,90,1126),'f');A=np.zeros((n,90,2),'f')
        P=np.zeros_like(A);M=np.zeros((n,91,4),'f');M[:,0]=s.state(env.motion())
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
                        if j['how'] in ('near','R'):a[i,0]=np.clip(a[i,0]+v,-1,1)
                        elif j['how']=='mix':a[i,0]=.9*v+.1*a[i,0]
                        else:a[i,0]=v
                A[live,t]=a[live,0]
                u=env.step_all_agents(a,live);hit=u['events'][:,0]
                M[live,t+1]=s.state(u['motion'][live])
                done=live&((hit>0)|u['terminated'][:,0].astype(bool)|u['truncated'][:,0].astype(bool))
                y[done]=np.where(hit[done]>0,hit[done],np.where(u['reached'][done,0],0,3))
                end[done]=t+1
            assert (end>0).all()
            for i,j in enumerate(js):
                T=int(end[i]);x=X[i,:T].copy();a=A[i,:T].copy()
                assert np.isfinite(x).all() and np.max(np.abs(a))<=1
                result.append(dict(pi=P[i,:T].copy(),motion=M[i,:T+1].copy(),m=j['m'],x=x,a=a,T=T,y=int(y[i]),hash=hasher(x,a),t=j['t'],how=j['how'],L=j['L']))
        finally:env.close()
    return result


os.chdir(root)
from worker22 import Cycle
seed=20261224
runid="p23_20261224_100k_01"
save,load,dump=s.save,s.load,s.dump
elig=set(load('split.json')['uniform'])
sha=load('evidence/point.json')['sha']
def csvout(f,rows):
    if rows:s.table(Path('tables')/(f+'.csv'),rows)
def ident(m):return dict(map_id=m,scenario_id=s.roster[m]['scenario_id'],track_id=int(s.roster[m]['track_id']))
def fp(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def key(j,v,repeat):
    z=[v,j['m'],j['t'],j['L'],j['how'],None if j['action'] is None else hasher(j['action']),repeat]
    return hashlib.sha256(json.dumps(z).encode()).hexdigest()
def install(model):
    env=s.environment([s.roster[min(elig)]],s.TROOT)
    try:s.install(model,env.envs[0])
    finally:env.close()
def changed(r):return np.linalg.norm(r['a']-r['pi'],axis=1)>=1.e-6
def nchange(r):return int(changed(r).sum())
def count(r):return max(0,min(r['L'],r['T']-r['t']))
def record(r):
    return dict(**ident(r['m']),id=r['id'],stage=r['stage'],version=r['version'],how=r['how'],start=r['t'],plan=r['L'],cover=count(r),changed=nchange(r),y=r['y'],T=r['T'],hash=r['hash'],source=r['file'],seconds=r['seconds'])
class Bank:
 def __init__(self,adult=False):
    self.lock=open('logs/run.lock','a');fcntl.flock(self.lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not Path('p0_gate.json').exists()
    s.enforce_strict_fp32(s.EVAL_SEED,label='P23')
    s.device='cpu';torch.set_num_threads(1)
    self.cache={};self.frames=0;self.v=sha
    Path('bulk/records').mkdir(exist_ok=True)
    for f in sorted(glob.glob('bulk/records/*.pt')):
        for r in torchload(f):
            assert r['id'] not in self.cache
            self.cache[r['id']]=r;self.frames+=r['T']
    if not adult:
        st={a:b for a,b in torchload('bulk/parent/resume-00100000.pt')['model'].items() if a.startswith(('_encoder.','_pi.'))}
        assert hasher(*(st[k].numpy() for k in sorted(st)))==sha
        install(st)
    self.beat('ready')
 def beat(self,stage):
    z=dict(run_id=runid,stage=stage,actual=len(self.cache),frames=self.frames,time=time.time(),pid=os.getpid(),submitted=0)
    dump('logs/heartbeat.json',z)
 def report(self,stage):
    self.beat(stage);csvout('native',list(map(record,self.cache.values())))
    print(stage,len(self.cache),self.frames,time.ctime())
 def run(self,jobs,stage,repeat=''):
    todo={}
    keys=[]
    for j in jobs:
        assert j['m'] in elig
        k=key(j,self.v,repeat);keys.append(k)
        if k not in self.cache:todo[k]=j
    assert len(self.cache)+len(todo)<=12000
    items=list(todo.items())
    for off in range(0,len(items),32):
        ks,js=zip(*items[off:off+32]);t=time.monotonic()
        f='bulk/records/%05d.pt'%len(self.cache)
        batch=drive(js)
        sec=(time.monotonic()-t)/len(js)
        for k,j,r in zip(ks,js,batch):
            r.update(id=k,stage=stage,version=self.v,file=f,seconds=sec,request=j,repeat=repeat)
            self.frames+=r['T']
        assert not Path(f).exists()
        save(f,batch)
        self.cache.update(zip(ks,batch));self.beat(stage)
    return [self.cache[k] for k in keys]
def tape(m,q,a,kind='fixed'):
    return sample(m,q,len(a),kind,np.array(a,dtype='f',copy=True))
def prefix(b,r,q):
    assert min(b['T'],r['T'])>q and b['m']==r['m']
    assert np.array_equal(b['x'][:q+1],r['x'][:q+1]) and np.array_equal(b['a'][:q],r['a'][:q])
    assert np.array_equal(b['motion'][:q+1],r['motion'][:q+1])
    assert abs(b['x'][q,-2]*90-(90-q))<1.e-4 and np.all(b['x'][q,1121:1124]==1)
def hist():return torchload('bulk/D20/pairs/99000.pt')['hist']
def layer(h):
    if not h:return 'first'
    if 'tape' not in h:return 'never'
    if h['y']:return 'regressed'
    if h['first']>=90000:return 'recent'
    return 'switch' if h['switches'] else 'stable'
def rost():
    rows=list(csv.DictReader(open('rosters/split.csv')))
    assert len(rows)==len({r['scenario_id'] for r in rows})==len({r['map_id'] for r in rows})==len(s.roster)
    assert {int(r['map_id']) for r in rows if r['pool']=='uniform'}==elig and len(elig)==6673
    for r in rows:
        i=ident(int(r['map_id']));assert i['scenario_id']==r['scenario_id'] and i['track_id']==int(r['track_id'])
    sc={r['scenario_id'] for r in rows if r['pool']=='uniform'}
    cross={}
    for f in sorted(glob.glob('eval/rosters/*.csv')):
        other={r['scenario_id'] for r in csv.DictReader(open(f))}
        cross[f]=[len(other),len(other&sc)];assert not (other&sc)
    first={r['m'] for r in load('bulk/Common/pairs/100000.trace.json')}
    first.update(r['m'] for r in load('bulk/Common/pairs/100000.json')['protect']['autonomous'])
    prev=set(map(int,open('excluded.txt')))
    h=hist();rg=np.random.default_rng(seed)
    pool=sorted(elig-first-prev)
    wire=rg.choice([m for m in pool if 'tape' in h.get(m,{})],16,replace=False).tolist()
    bins=defaultdict(list)
    for m in rg.permutation(sorted(set(pool)-set(wire))).tolist():bins[layer(h.get(m))].append(m)
    raw={k:len(v) for k,v in bins.items()}
    rows=[]
    for b in range(16):
        ids=[]
        for k,n in zip(['regressed','switch','recent','stable','never','first'],[20,16,4,10,10,4]):
            ids.extend(bins[k][:n]);del bins[k][:n]
        while len(ids)<64:ids.append(bins['switch'].pop())
        rg.shuffle(ids)
        for m in ids:
            a=h.get(m,{})
            rows.append(dict(**ident(m),block=b,idx=len(rows),layer=layer(a),seen=a.get('seen'),first=a.get('first'),last=a.get('last'),switches=a.get('switches'),streak=a.get('streak')))
    assert len({r['map_id'] for r in rows})==1024
    csvout('pool',rows)
    dump('rosters/p0.json',dict(wire=wire,excluded=sorted(first|prev),blocked_for_R=[r['map_id'] for r in rows],common=len(first),cross=cross,bins=raw))
def calib():
    rost();h=hist();a=load('rosters/p0.json')['wire']
    bank=Bank()
    b=bank.run([sample(m) for m in a],'wire_auto')
    rep=bank.run([tape(m,0,h[m]['tape']) for m in a],'wire_tape')
    assert all(map(yes,rep))
    mix=bank.run([tape(m,0,h[m]['tape'],'mix') for m in a],'wire_mix')
    alt=bank.run([tape(m,0,[[.18,-.18]]*3,'R') for m in a],'wire_R')
    for g,r,m,v in zip(b,rep,mix,alt):
        prefix(g,r,0);prefix(g,m,0);prefix(g,v,0)
        assert np.array_equal(v['a'][0],np.clip(g['a'][0]+np.array([.18,-.18],'f'),-1,1))
    same=bank.run([sample(a[0]),tape(a[1],0,h[a[1]]['tape'])],'wire_check','repeat')
    assert eq(b[0],same[0]) and eq(rep[1],same[1])
    err=[r['pi']-r['a'] for r in rep]
    e=np.concatenate(err);amp=np.clip(np.median(abs(e),axis=0),.02,.18)
    timing=float(np.median([np.argmax(abs(d).sum(1))/len(d) for d in err]))
    cal=dict(amp=amp.tolist(),timing=timing,median=np.median(abs(e),axis=0).tolist(),n=len(e),maps=a,errors=[x.tolist() for x in err],elapsed=sum(r['seconds'] for r in bank.cache.values()))
    bank.report('wire_pass');dump('evidence/calibration.json',cal)
    del cal['errors'];print(cal)
if __name__=='__main__':calib()
