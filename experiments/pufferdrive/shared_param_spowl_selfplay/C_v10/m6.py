"""M6 offline task rollout. Train only separate readouts; native execution runs on temporary actors."""
import sys, json
from copy import deepcopy
from pathlib import Path
from time import perf_counter as clock
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT.parent/'C_v9'),str(ROOT.parent)]
from interventions import (load_agent, read, restore, rng_copy, policy_actions, EVAL_SEED,
                           atomic_torch_save, enforce_strict_fp32, VAL_MAP_IDS_PATH)
from C_v9.intervention_probes import Forks, candidates
from C_v9.evaluate import _rollout
from C_v9.cv9_replay import complete_parent
from C_v8.cv8_model import math, task_scores
from common_sp import atomic_write_json
import cv6_env
from all_agents_env import DDR_PARAMS_PATH
cv6_env.ROOT=ROOT
cv6_env.BUILD=ROOT/'build/m6'
OUT=ROOT/'analysis/m6'
STORE=ROOT/'artifacts/m6'
BASE=ROOT.parent/'C_v8/A'
V9=ROOT.parent/'C_v9/artifacts/interventions'
SPEC=json.loads((ROOT/'configs/m6.json').read_text())
NET=SPEC['probe']
SEED=SPEC['training_seed']
BATCH=SPEC['first_action']['batch']
MODES=SPEC['horizons']
RD,RG=SPEC['discount_drive'],SPEC['discount_goal']
assert RD==.95 and RG==.99 and EVAL_SEED==SPEC['seed']
ddr=json.loads(DDR_PARAMS_PATH.read_text())


def amp(d,radius):
    return ddr['goal_weight']*np.clip((np.asarray(d)-radius)/ddr['goal_ramp_m'],0.,1.)


def readouts(n):
    # Separate regressions avoid interpreting the original weighted cost head as a probability.
    def layer(k):
        return nn.Sequential(nn.Linear(n,NET['hidden']),nn.Mish(),nn.Linear(NET['hidden'],k))
    return nn.ModuleList([layer(1),layer(4)])


def rmse(x,y):
    return float((x-y).square().mean().sqrt())


@torch.no_grad()
def drift(ag,heads,x,y,events,validation,episodes):
    """Use matched five-action windows before any real reset, not invented continuations."""
    start=np.flatnonzero(validation)
    start=start[start+4<len(x)]
    start=start[episodes[start]==episodes[start+4]]
    start=np.random.default_rng(SEED).permutation(start)[:32768]
    allpred=[]
    for sl in range(0,len(start),1024):
        ids=start[sl:sl+1024]
        z=x[ids,:-2].to(ag.device)
        pred=[]
        for h in range(5):
            a=x[ids+h,-2:].to(ag.device)
            obs=x[ids+h,:-2].to(ag.device)
            za=torch.cat([z,a],-1)
            evt=events[ids+h].to(ag.device)
            event_p=heads[1](za).softmax(-1)
            incident=event_p[:,2:].sum(1)
            normal=event_p[:,1]
            error=heads[0](za).squeeze(-1)*heads.sd+heads.mu-y[ids+h].to(ag.device)
            pred.append(torch.stack(((z[:,:512]-obs[:,:512]).square().mean(1), error.abs(),
                         (incident-(evt>=2).float()).square(),(normal-(evt==1).float()).square()),1))
            if h<4:
                z=ag.model.next(z,a,None)
        allpred.append(torch.stack(pred).cpu())
    mean=torch.cat(allpred,1).mean(1).numpy()
    return [dict(step=i+1,valid=len(start),pre_action_latent_mse=float(a),
                 drive_mae=float(b),incident_brier=float(c),safe_goal_brier=float(d))
            for i,(a,b,c,d) in enumerate(mean)]


def fit(ag):
    path=STORE/'readout.pt'
    if not path.exists():
        start=clock()
        state=torch.load(BASE/'checkpoints/resume.pt',map_location='cpu',mmap=True,weights_only=False)
        assert state['gradient_updates']==300000 and state['group']=='A' and state['experiment']=='C_v8'
        replay=state['replay']
        f=replay['fields']
        ix=complete_parent(replay)[0]
        nxt=(ix+1)%replay['capacity']
        assert torch.equal(f['episode'][ix],f['episode'][nxt])
        maps=f['map_id'].numpy()[ix]
        m=np.random.default_rng(SEED).permutation(10000)
        n=int(len(m)*NET['train_map_fraction'])
        q=n+int(len(m)*NET['gradient_map_fraction'])
        tr,g,v=[np.isin(maps,u) for u in (m[:n],m[n:q],m[q:])]
        assert ((tr.astype(int)+g+v)==1).all()
        episodes=f['episode'].numpy()[ix]
        y=f['reward'][nxt]-f['r_goal'][nxt]
        events=2*(f['native_event'][nxt]!=0).long()+f['terminated'][nxt].long()
        robot=[]
        with torch.no_grad():
            for k in range(0,len(ix),2048):
                piece=slice(k,k+2048)
                obs=torch.cat([f[key][ix[piece]] for key in ('obs','condition','task_clock')],-1)
                z=ag.model.encode(obs.to(ag.device),None)
                robot.append(torch.cat((z.cpu(),f['action'][nxt[piece]]),-1))
        x=torch.cat(robot)
        del robot
        assert torch.isfinite(y).all() and torch.isfinite(x).all() and (x[:,-3]>.5/90).all()
        # Independent probe frames for the temporary actor gradient and RMS matching.
        gi=np.random.default_rng(SEED+1).choice(np.flatnonzero(g),NET['probe_frames'],replace=False)
        initial=dict(z=x[gi,:-2].contiguous().clone(),amplitude=f['m_i'][ix[gi],None],
                     clean=f['clean'][ix[gi],None],indices=ix[gi],maps=maps[gi])
        radius=state['runtime']['native']['goal_radius']
        assert np.allclose(initial['amplitude'][:,0].numpy(),amp(f['initial_goal_distance'][ix[gi]].numpy(),radius),atol=1e-5)
        del replay,f,state
        torch.manual_seed(SEED)
        net=readouts(x.shape[1]).to(ag.device)
        net.mu,net.sd=float(y[tr].mean()),float(y[tr].std())
        opt=torch.optim.Adam(net.parameters(),lr=NET['lr'])
        rng=np.random.default_rng(SEED)
        steps=0
        print('M6 encoded',len(y),'frames, readout train / policy probe / readout test:',int(tr.sum()),int(g.sum()),int(v.sum()),flush=True)
        encoded_time=clock()-start
        for epoch in range(NET['epochs']):
            order=rng.permutation(np.flatnonzero(tr))
            for j in range(0,len(order),NET['batch_size']):
                ids=order[j:j+NET['batch_size']]
                a=x[ids].to(ag.device)
                reward=(y[ids].to(ag.device)-net.mu)/net.sd
                loss=F.mse_loss(net[0](a).squeeze(-1),reward)+F.cross_entropy(net[1](a),events[ids].to(ag.device))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                steps+=1
            print('readout epoch',epoch+1,'last batch loss',float(loss.detach()),flush=True)
        net.requires_grad_(False).eval()
        fit_time=clock()-start-encoded_time
        with torch.no_grad():
            val=x[v]
            pred=torch.cat([torch.cat((net[0](p.to(ag.device))*net.sd+net.mu,net[1](p.to(ag.device)).softmax(-1)),1).cpu() for p in val.split(2048)])
            assert torch.isfinite(pred).all()
            truth=events[v]
            info=dict(train_maps=np.unique(maps[tr]).tolist(),actor_maps=np.unique(maps[g]).tolist(),
                      heldout_maps=np.unique(maps[v]).tolist(),train_frames=int(tr.sum()),heldout_frames=int(v.sum()),
                      encoded_seconds=encoded_time,fit_seconds=fit_time,offline_updates=steps,
                      drive_mae=float((pred[:,0]-y[v]).abs().mean()),drive_rmse=rmse(pred[:,0],y[v]))
            for name,score,flag in [('incident',pred[:,3:].sum(1),truth>=2),('goal',pred[:,2],truth==1),('reach',pred[:,2]+pred[:,4],truth%2==1)]:
                label=flag.float()
                info[name]=dict(brier=float((score-label).square().mean()),true=float(label.mean()),pred=float(score.mean()))
            info['open_loop']=drift(ag,net,x,y,events,v,episodes)
            info['total_seconds']=clock()-start
            info['radius']=float(radius)
            print('validation', {k:v for k,v in info.items() if not k.endswith('_maps')})
        atomic_torch_save(dict(params=net.state_dict(),inp=x.shape[1],mu=net.mu,sd=net.sd,actor=initial,info=info),path)
    save=read(path)
    atomic_write_json(OUT/'readout.json',save['info'])
    net=readouts(save['inp'])
    net.load_state_dict(save['params'])
    net.mu,net.sd=save['mu'],save['sd']
    return net.to(ag.device).eval().requires_grad_(False),save['actor'],save['info']['radius']


def load():
    STORE.mkdir(exist_ok=True,parents=True)
    OUT.mkdir(exist_ok=True,parents=True)
    enforce_strict_fp32(EVAL_SEED,label='C_v10/M6')
    ag,_=load_agent('R',300000)
    ag.model.eval().requires_grad_(False)
    assert ag.group=='A' and ag.mode=='fixed_length' and ag.discount==RD and ag.gamma_goal==RG
    return ag


if __name__=='__main__':
    ag=load()
    probe, frames, radius=fit(ag)
