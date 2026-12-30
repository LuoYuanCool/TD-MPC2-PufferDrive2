"""Vehicle-only H3 receding-horizon control, no mutable planning state."""
from pathlib import Path
from contextlib import contextmanager
import hashlib,json,time
import numpy as np
import torch
from pilot_model import B_P,task_scores,safety_members,integrate
from C_v11.imagination import sampled_action
from common import math as tdmath
from core26 import control_next
ROOT=Path(__file__).resolve().parent/'P26B/pilot_02_mppi'
CFG=json.loads((ROOT/'configs/search.json').read_text())
assert CFG['b_P']==B_P and [CFG[i] for i in ('H','iterations','K','elite','prior','gaussian','seed')]==[3,2,64,8,7,56,1]
PEN=CFG['lambda_plan']/B_P

def normals(keys):
    # One counter per (iteration, non-baseline candidate, horizon index, channel).
    seeds=np.fromiter((int.from_bytes(hashlib.blake2b('|'.join(map(str,(1,*k))).encode(),digest_size=8).digest(),'little')
                       for k in keys),np.uint64,count=len(keys))
    x=seeds[:,None]+np.arange(1,757,dtype=np.uint64)*np.uint64(0x9E3779B97F4A7C15)
    x=(x^(x>>30))*np.uint64(0xbf58476d1ce4e5b9)
    x=(x^(x>>27))*np.uint64(0x94d049bb133111eb)
    u=((x^(x>>31))>>12).astype('float64')
    return torch.from_numpy((u+.5)*(2./2**52)-1).erfinv_().mul_(2.**.5).float().reshape(len(keys),2,63,3,2)

def deterministic(model,z):
    return model._pi(z).chunk(2,-1)[0].tanh()

@contextmanager
def frozen_mode(model,read):
    # Do not cascade train(True) into frozen submodules on return.
    old=[m for root in (model,read) for m in root.modules() if m.training]
    try:
        for m in old: m.training=False
        yield
    finally:
        for m in old: m.training=True

def elites(x,scores):
    finite=torch.isfinite(scores)&torch.isfinite(x).all((-1,-2))
    scores=scores.masked_fill(~finite,-torch.inf)
    idx=scores.argsort(dim=1,descending=True,stable=True)[:,:8]
    s=scores.gather(1,idx)
    ok=s.isfinite()
    n=ok.sum(1,keepdim=True).clamp_min(1)
    avg=s.masked_fill(~ok,0).sum(1,keepdim=True)/n
    sd=(((s-avg).masked_fill(~ok,0)**2).sum(1,keepdim=True)/n).sqrt()
    v=(s-s[:,:1])/sd.clamp_min(CFG['temperature_floor'])
    wt=v.masked_fill(~ok,-torch.inf).softmax(1).nan_to_num(0)[:,:,None,None]
    a=x.gather(1,idx[:,:,None,None].expand(-1,-1,3,2)).masked_fill(~ok[:,:,None,None],0)
    mean=(wt*a).sum(1).clamp(-1,1)
    std=(wt*(a-mean[:,None])**2).sum(1).sqrt().clamp(CFG['min_std'],CFG['max_std'])
    return idx,mean,std,s[:,0],a[:,0],finite.sum(1)

def select(base,mu,s,possible):
    good=possible&s.isfinite().all(1)&mu.isfinite().all((1,2))
    take=good&(s[:,1]>s[:,0])
    return torch.where(take[:,None,None],mu,base),good,take

class Planner:
    def __init__(self,agent,read):
        self.ag,self.read,self.model,self.device=agent,read,agent.model,agent.device
        assert abs(float(agent.discount)-.95)<1e-6 and not agent.cfg.multitask
    def tensor(self,x):
        return torch.as_tensor(x,dtype=torch.float32,device=self.device)
    def score(self,z0,amp,x,eps=None,mu=None,std=None):
        """x: [N,K,H,2]. eps=None evaluates supplied actions only. H=1 fills suffix by Actor."""
        n,k=x.shape[:2]
        if eps is not None: k=64
        z=z0[:,None,:].expand(-1,k,-1).reshape(n*k,-1)
        c=self.c0[:,None,:].expand(-1,k,-1).reshape(n*k,-1)
        ok=self.ag.before_deadline(z)
        actions=[]; components={}
        def flow():
            nonlocal z,c
            for h in range(3):
                if eps is not None:
                    zp=c.view(n,k,-1)[:,:8]
                    # Column zero is the actual Actor proposal (possibly stochastic) at step zero.
                    a0=x[:,0,h] if h==0 else deterministic(self.model,zp[:,0])
                    prior=sampled_action(self.model,zp[:,1:8],eps[:,:7,h])
                    center=a0 if mu is None else mu[:,h]
                    sigma=CFG['init_std'] if std is None else std[:,None,h]
                    act=torch.cat((a0[:,None],prior,(center[:,None]+eps[:,7:,h]*sigma).clamp(-1,1)),1)
                else:
                    act=x[:,:,h] if h<x.shape[2] else deterministic(self.model,c).view(n,k,2)
                actions.append(act)
                a=act.reshape(n*k,2)
                drive,event=self.read(z,a)
                if h==0: components['immediate']=event[:,2:].sum(-1,keepdim=True)*ok
                nxt=self.model.next(z,a,None)
                c=control_next(c,z,nxt,self.ag.bridge.M,self.ag.bridge.b)
                z=nxt
                alive=self.ag.before_deadline(z)
                z=torch.where(alive,z,0.)
                c=torch.where(alive,c,0.)
                yield drive,event,alive
        def tail():
            a=deterministic(self.model,c)
            logits=self.model.Q(z,a,None,return_type='all')
            assert logits.shape[0]==5
            q=tdmath.two_hot_inv(logits,self.ag.cfg).mean(0)
            sg=task_scores(self.ag,z,a)[0]
            p=safety_members(self.ag,z,a,detach=True)[0].mean(0)
            return q,sg,p
        def tracked():
            w=ok.float(); risk=torch.zeros_like(w)
            for drive,event,alive in flow():
                risk=risk+w*(event[:,2:3]+event[:,3:4])
                w=w*event[:,:1]*alive
                yield drive,event,alive
            components['window']=risk
        jd,jt,jp=integrate(tracked(),ok,torch.ones_like(ok),tail)
        components['tail']=jp-components['window']
        out={key:v.reshape(n,k) for key,v in components.items()}
        jr=jd.reshape(n,k)+amp.view(-1,1)*jt.reshape(n,k)
        rs=self.ag.scale(jr)
        assert jr.dtype==torch.float32 and rs.shape==jr.shape
        out.update(jr=jr,jp=jp.view(n,k),r_score=rs,s_score=rs-PEN*jp.view(n,k))
        return torch.stack(actions,2),out

    @torch.no_grad()
    def evaluate(self,obs,actions,amp):
        with frozen_mode(self.model,self.read):
            self.c0=self.ag.ec['state'](self.tensor(obs))
            z=self.model.encode(self.tensor(obs),None)
            x=self.tensor(actions).reshape(len(z),1,-1,2)
            assert x.shape[2] in (1,3)
            _,out=self.score(z,self.tensor(amp),x)
            p=task_scores(self.ag,z,x[:,0,0])[2]
            out.update(task_collision=p[:,90:91],task_offroad=p[:,91:92])
            return {k:v.flatten().cpu().numpy() for k,v in out.items()}

    def search(self,z,b,amp,noise,mode,details):
        key={'R':'r_score','S':'s_score'}[mode]
        stats={}; best=None; mu=std=None
        for it in range(2):
            seq,out=self.score(z,amp,b[:,None,None],noise[:,it],mu,std)
            idx,mu,std,win,x,cnt=elites(seq,out[key])
            stats[f'finite_{it}']=cnt
            if not it:
                baseline=seq[:,0]; best=win; bestseq=x
                ri,si=[out[t].masked_fill(~out[t].isfinite(),-torch.inf).argsort(dim=1,descending=True,stable=True)[:,:8] for t in ('r_score','s_score')]
                stats.update(pool_diff=ri[:,0]!=si[:,0],overlap=(ri[:,:,None]==si[:,None,:]).any(-1).float().mean(1))
                take=lambda a,i:a.gather(1,i[:,:1]).flatten()
                ra,sa=[seq[:,:,0].gather(1,i[:,:1,None].expand(-1,-1,2)).squeeze(1) for i in (ri,si)]
                stats['pool_action_diff']=(ra-sa).abs().amax(1)>1e-5
                for label,i in [('R',ri),('S',si)]:
                    dr=take(out['r_score'],i)-out['r_score'][:,0]
                    dp=take(out['jp'],i)-out['jp'][:,0]
                    stats.update({label+'_dr':dr,label+'_dp':dp,label+'_penalty':PEN*dp,label+'_net':dr-PEN*dp})
            else:
                bestseq=torch.where((win>best)[:,None,None],x,bestseq)
                best=torch.maximum(win,best)
        # Rescore baseline, final mixture and sampled winner together, including the tails.
        _,v=self.score(z,amp,torch.stack((baseline,mu,bestseq),1))
        chosen,valid,accept=select(baseline,mu,v[key],(stats['finite_0']>0)&(cnt>0)&(baseline.isfinite().all((1,2))))
        delta=(chosen[:,0]-b).abs().amax(1)
        stats.update(valid=valid,accept=accept,changed=delta>1e-5,delta=delta,nonzero=delta>0,
                     base_score=v[key][:,0],mean_score=v[key][:,1],best_score=v[key][:,2])
        for f in ('jr','jp','r_score','s_score'):
            stats['base_'+f]=v[f][:,0]
            stats[f]=torch.where(accept,v[f][:,1],v[f][:,0])
        stats['gap']=stats['best_score']-stats[key]
        stats['penalty']=PEN*(stats['jp']-stats['base_jp'])
        if details:
            stats.update(baseline_seq=baseline,mean_seq=mu,best_seq=bestseq,chosen_seq=chosen)
        return chosen[:,0],stats

    @torch.no_grad()
    def plan(self,obs,base,amp,keys,mode='S',details=False):
        t=time.perf_counter(); n=len(keys)
        assert n==len(obs)==len(base)==len(amp)>0
        if not np.isfinite(base).all() or np.max(np.abs(base))>1: raise ValueError('Actor proposal outside domain')
        with frozen_mode(self.model,self.read):
            noise=normals(keys).to(self.device)
            a,b,m=self.tensor(obs),self.tensor(base),self.tensor(amp)
            start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            start.record()
            # Keep identical GEMM dimensions across slot moves, tails and batch splits.
            pieces=[]
            for i in range(0,n,64):
                l=min(64,n-i)
                pad=lambda v:v[i:i+64] if l==64 else torch.cat([v[i:i+l],v[i:i+1].expand(64-l,*v.shape[1:])])
                self.c0=self.ag.ec['state'](pad(a))
                z=self.model.encode(pad(a),None)
                out,d=self.search(z,pad(b),pad(m),pad(noise),mode,details)
                pieces.append((out[:l],{k:v[:l] for k,v in d.items()}))
            y=torch.cat([v for v,_ in pieces])
            data={k:torch.cat([q[k] for _,q in pieces]) for k in pieces[0][1]}
            end.record()
            fields=list(data)
            packed=torch.stack([data[k].float() for k in fields if data[k].ndim==1],1).cpu().numpy()
            result={k:packed[:,i].astype(bool) if data[k].dtype==torch.bool else packed[:,i] for i,k in enumerate(fields[:packed.shape[1]])}
            if details:
                result.update({k:t.cpu().numpy() for k,t in data.items() if t.ndim>1})
            y=y.cpu().numpy()
            assert np.isfinite(y).all() and np.all(np.abs(y)<=1)
        self.last_timing={'n':n,'computed_rows':64*len(pieces),'model_ms':start.elapsed_time(end),'wall_ms':1000*(time.perf_counter()-t)}
        return y,result
