"""Isolated deterministic WOMD fork service. No learner, no train RNG, no test feedback."""
import sys,os,time,hashlib,json,math
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
import torch
import collect17 as s
from cohorts17 import initial
from base26 import *
from core09 import mu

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
        U=np.zeros((n,90,2),'f');P=np.zeros((n,90,2),'f');X=np.zeros((n,90,1126),'f');A=np.zeros((n,90,2),'f')
        inp=np.zeros((32,1126),'f')
        try:
            for t in range(90):
                live=y<0
                if not live.any():break
                x=env.actor_observations()[:,0]
                X[live,t]=x[live]
                inp[:n]=x
                a=np.zeros((n,env.cap,2),'f')
                raw=mu(s.encode(inp),s.m)[:n];U[live,t]=raw.numpy()[live]
                a[:,0]=raw.tanh().numpy()
                P[live,t]=a[live,0]
                for i,j in enumerate(js):
                    h=t-j['t']
                    if live[i] and 0<=h<j['L']:
                        d=j['action']
                        v=d if d.ndim==1 else d[h]
                        if j['how']=='feedback':a[i,0]=(raw[i]+torch.from_numpy(v)).tanh().numpy()
                        elif j['how']=='near':a[i,0]=np.clip(a[i,0]+v,-1,1)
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
                result.append(dict(mu=U[i,:T].copy(),pi=P[i,:T].copy(),m=j['m'],x=x,a=a,T=T,y=int(y[i]),hash=hasher(x,a),t=j['t'],how=j['how'],L=j['L']))
        finally:env.close()
    return result


os.chdir(root)

def init(state,planned=False):
    s.enforce_strict_fp32(s.EVAL_SEED,label='WOMD26')
    torch.set_num_threads(1);s.device='cpu'
    s.TROOT=str(HOME/'maps')
    assert not planned
    st=state
    assert all(n.startswith(('_encoder.','_pi.')) for n in st)
    env=s.environment([s.roster[min(rd('rosters/legal.json')['train'])]],s.TROOT)
    try:s.install(st,env.envs[0])
    finally:env.close()
    assert digest(s.m)==digest(st)
    return s.m
def ident(m):return dict(map_id=m,scenario_id=s.roster[m]['scenario_id'],track_id=int(s.roster[m]['track_id']))
def scope():
    h=rd('rosters/legal.json')
    reg=rows('rosters/split.csv')
    for r in reg:
        z=ident(int(r['map_id']));assert r['scenario_id']==z['scenario_id'] and z['track_id']==int(r['track_id'])
    return h
