"""Strict CPU simulation service. Only the worker processes import the log-traffic binding."""
from common27 import *
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

def setup():
 global s,mu,refs,loaded
 os.environ['CUDA_VISIBLE_DEVICES']=''
 import collect17 as s
 from core09 import mu
 os.chdir(H);torch.set_num_threads(1)
 torch.set_float32_matmul_precision('highest');torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
 torch.manual_seed(20261119)
 s.device='cpu';s.TROOT=str(M)
 assert s.EVAL_SEED==20261119
 refs={};loaded=None

def install(p):
 global loaded
 if loaded==p:return
 env=s.environment([roster[learn[0]]],str(M))
 try:
    if not refs:
        for k in [20,26]:
            s.install(get(I/f'ref{k}.pt')['model'],env.envs[0]);refs[k]=(s.net,s.m)
    ck=get(p);assert digest(ck['model'])==ck['sha']
    s.install(ck['model'],env.envs[0]);loaded=p
 finally:env.close()

@torch.inference_mode()
def block(args):
 p,js,mode=args
 install(p)
 if mode=='baseline':
    info=s.enforce_strict_fp32(s.EVAL_SEED,label='P27v3')
    info['sources']=modules();return info
 if mode in ('official','replication'):
    from cohorts17 import directory
    d=directory('replication') if mode=='replication' else str(M)
    y,t=s.rollout(js,d,s.m)
    return [dict(map_id=key(r)[0],scenario_id=key(r)[1],track_id=key(r)[2],y=int(a),T=int(b)) for r,a,b in zip(js,y,t,strict=True)]
 # Each job has a map and optionally a fixed innovation sequence and feedback direction.
 n=len(js);assert n<=32
 maps=[j['m'] for j in js];env=s.environment([roster[m] for m in maps],str(M))
 y=np.full(n,-1);end=np.zeros(n,int);inp=np.zeros((32,1126),'f')
 X=np.zeros((n,90,1126),'f');U=np.zeros((n,90,2),'f');B=U.copy()
 noise=np.zeros_like(U);D=U.copy();alpha=np.zeros((n,1),'f');groups=defaultdict(list)
 for i,j in enumerate(js):
    if 'noise' in j:
        noise[i]=j['noise'];alpha[i]=j['alpha'];D[i]=j['d']
        if j.get('ref'):groups[j['ref']].append(i)
 try:
    for t in range(90):
        live=y<0
        if not live.any():break
        inp[:n]=env.actor_observations()[:,0]
        X[live,t]=inp[:n][live];b=mu(s.encode(inp),s.m)[:n].numpy()
        for k,ix in groups.items():
            act=[i for i in ix if live[i]]
            if not act:continue
            net,w=s.net,s.m;s.net,s.m=refs[k]
            try:D[act,t]=mu(s.encode(inp[act]),s.m).numpy()-b[act]
            finally:s.net,s.m=net,w
        raw=b+alpha*D[:,t]+noise[:,t] if mode=='sample' else b
        B[live,t]=b[live];U[live,t]=raw[live]
        a=np.zeros((n,env.cap,2),'f');a[:,0]=torch.from_numpy(raw).tanh().numpy()
        o=env.step_all_agents(a,live);hit=o['events'][:,0]
        stop=live&((hit>0)|o['terminated'][:,0].astype(bool)|o['truncated'][:,0].astype(bool))
        y[stop]=np.where(hit[stop]>0,hit[stop],np.where(o['reached'][stop,0],0,3));end[stop]=t+1
 finally:env.close()
 assert (end>0).all() and np.isfinite(U).all() and np.isfinite(X).all()
 ret=[]
 for i,m in enumerate(maps):
    t=int(end[i]);d=dict(m=m,y=int(y[i]),T=t)
    if mode!='short':
        b=B[i,:t];x=X[i,:t];u=U[i,:t]
        d['trace']=hashlib.sha256(x.tobytes()+u.tobytes()).hexdigest()
        if mode!='hash':d['mu']=b.copy()
        if mode in ('sample','center'):d['x']=x.copy()
        if mode=='sample':d.update(u=u.copy(),d=D[i,:t].copy())
    ret.append(d)
 return ret

class Fleet:
 def __init__(self,n=8):
    self.work=ProcessPoolExecutor(n,mp_context=mp.get_context('spawn'),initializer=setup)
    self.counts=Counter()
 def run(self,p,js,mode='short',cost=None):
    if mode not in ('official','replication','baseline'):assert all(j['m'] in pool or (mode=='short' and j['m'] in audit) for j in js)
    batch=48 if mode in ('official','replication') else 32
    args=[(p,js[i:i+batch],mode) for i in range(0,len(js),batch)]
    out=[row for chunk in self.work.map(block,args) for row in chunk]
    assert len(out)==len(js) and all(o['y'] in (0,1,2,3) and 0<o['T']<=90 for o in out)
    self.counts[cost or mode]+=len(js)
    return out
 def clean(self,p,ids,mode='short',cost=None):return self.run(p,[dict(m=m) for m in ids],mode,cost)
 def close(self):self.work.shutdown()
