"""Fit the V11 readouts using only complete real lives in this run's warmup."""
from time import perf_counter
import numpy as np
import torch
from C_v11.readout import Readouts, OnlineReadout, load_for_eval, _state, NET

def fit(ag,rep,spec):
    cfg=spec['readout']
    seed=cfg['seed_base']+spec['seed']
    assert all(cfg[k]==NET[k] for k in ('epochs','batch_size','lr','hidden'))
    start=perf_counter()
    assert rep.total_rows<rep.capacity and not (rep.queue or rep.full or rep.pending)
    f=rep._buffer._storage._storage
    assert rep.num_eps==len(rep.episodes)
    ix=torch.as_tensor(np.concatenate([np.arange(s,s+n-1) for s,n in rep.episodes]),device=f['obs'].device)
    nxt=ix+1
    assert torch.equal(f['episode'][ix],f['episode'][nxt])
    assert len(ix)==rep.total_rows-rep.num_eps
    with torch.no_grad():
        y=(f['reward'][nxt]-f['r_goal'][nxt]).to(ag.device)
        events=(2*(f['native_event'][nxt]!=0).long()+f['terminated'][nxt].long()).to(ag.device)
        ag.model.eval()
        enc=[]
        for b in ix.split(2048):
            obs=torch.cat([f[k][b] for k in ('obs','condition','task_clock')],-1)
            enc.append(torch.cat((ag.model.encode(obs.to(ag.device),None),f['action'][b+1].to(ag.device)),-1))
        x=torch.cat(enc)
        assert torch.isfinite(y).all() and torch.isfinite(x).all() and (x[:,-3]>.5/90).all()
    rng=np.random.default_rng(seed)
    with torch.random.fork_rng(devices=[ag.device]):
        torch.random.default_generator.manual_seed(seed)
        read=Readouts(x.shape[-1],float(y.mean()),float(y.std())).to(ag.device)
        opt=torch.optim.Adam(read.parameters(),lr=cfg['lr'])
        steps=0
        for ep in range(cfg['epochs']):
            ix=torch.as_tensor(rng.permutation(len(x)),device=ag.device)
            for b in ix.split(cfg['batch_size']):
                mse,ce=read.losses(x[b],y[b],events[b])
                opt.zero_grad(set_to_none=True)
                (mse+ce).backward()
                opt.step()
                steps+=1
        opt.zero_grad(set_to_none=True)
        read.eval().requires_grad_(False)
        info=dict(seed=seed,config=cfg,train_frames=len(x),complete_lives=rep.num_eps,
                  event_counts=torch.bincount(events,minlength=4).tolist(),mu=read.mu,sd=read.sd,
                  offline_updates=steps,last_mse=float(mse.detach()),last_ce=float(ce.detach()),
                  total_seconds=perf_counter()-start)
        return OnlineReadout(_state(read,opt,info),ag.device)
