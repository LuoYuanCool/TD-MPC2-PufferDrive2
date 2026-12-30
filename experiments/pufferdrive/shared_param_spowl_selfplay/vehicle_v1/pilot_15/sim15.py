"""P15 WOMD closed-loop branches. 0 in the schedule replays an explicit command."""
import csv, time, zlib
from pathlib import Path
import numpy as np
import torch
from frozen import get_model, policy, environment, scenarios, model11
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'out'
model11.env._private_bridge.__globals__['BUILD']=ROOT/'cache'
directory,_=scenarios('dev')
torch.backends.cuda.matmul.allow_tf32=False
TCH=['D300','C275','C300','P350']
BATCH=256
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def write(p,rows):
    with p.open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
def load(names):
    models={}
    for j,name in enumerate(names,1):
        ag=get_model(name)
        if name=='P350':
            ag.model._encoder.cuda()
            ag.model._pi.cuda()
            ag.device=torch.device('cuda')
        ag.model.requires_grad_(False)
        models[j]=ag
    return models

def simulate(rows,models,path,tag,route=None,tape=None,record=False):
    start=time.monotonic()
    n=len(rows)
    y=np.full(n,-1)
    end=np.zeros(n,int)
    crc=np.zeros((n,90),np.uint32)
    a=np.zeros((n,90,2),'f') if tape is None else tape.copy()
    obs=np.zeros((n,90,1126),'f') if record else None
    counts=np.zeros(len(models)+1,int)
    calls=0
    for i in range(0,n,BATCH):
        part=rows[i:i+BATCH]
        e=environment(part,directory)
        try:
            idx=np.arange(i,i+len(part))
            assert (e.targets==0).all() and (e.active_counts==1).all()
            if 'bearing_deg' not in part[0]:
                xy=e.obs_all[:,0,:2].astype(float)
                for r,b in zip(part,np.degrees(np.arctan2(xy[:,1],xy[:,0]))):r['bearing_deg']=b
            act=np.zeros((len(part),e.cap,2),'f')
            pad=np.zeros((BATCH,1126),'f')
            for t in range(90):
                live=y[idx]<0
                if not live.any():break
                j=idx[live]
                x=e.actor_observations()[live,0]
                crc[j,t]=[zlib.crc32(v) for v in x]
                if record:obs[j,t]=x
                route_now=route[j,t] if isinstance(route,np.ndarray) else np.full(len(j),route)
                for k in np.unique(route_now):
                    take=route_now==k
                    m=int(take.sum())
                    counts[k]+=m
                    if k:
                        pad[:m]=x[take]
                        a[j[take],t]=policy(models[k],pad)[:m]
                        calls+=1
                act[live,0]=a[j,t]
                o=e.step_all_agents(act,live)
                hit=o['events'][:,0]
                done=live&((hit>0)|o['terminated'][:,0]|o['truncated'][:,0])
                end[idx[done]]=t+1
                y[idx[done]]=np.where(hit>0,hit,np.where(o['reached'][:,0],0,3))[done]
        finally:e.close()
    assert (y>=0).all() and np.isfinite(a).all() and abs(a).max()<=1 and end.sum()==counts.sum()
    with (path/'cost.csv').open('a') as f:
        if f.tell()==0:print('tag,n,steps,inferences,calls,seconds,peak_MiB',file=f)
        print(tag,n,end.sum(),counts[1:].sum(),calls,round(time.monotonic()-start,3),round(torch.cuda.max_memory_allocated()/2**20),sep=',',file=f)
    print(tag,n,np.bincount(y,minlength=4),end.sum(),round(time.monotonic()-start,2),flush=True)
    return dict(y=y,end=end,a=a,crc=crc,x=obs)

def common(out,idx,ref,until):
    mask=np.arange(90)<np.asarray(until)[:,None]
    assert np.array_equal(out['crc'][mask],ref['crc'][idx][mask])
def save(p,out):
    np.savez_compressed(p,**{k:v for k,v in out.items() if v is not None})
