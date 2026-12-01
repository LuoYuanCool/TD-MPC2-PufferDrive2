"""Replay the fixed anchors and compare physics and implicit guidance in native C."""
from collections import defaultdict
from hashlib import sha256

import numpy as np
import torch

from experiment_io import DIAG, EVAL_SEED, HORIZONS, OUT, dump, model, physical, read, read_anchors, write_csv
from differentiate import mean_actor, objective
from simulate import collect_slots, restore
from mixed_env import rng_copy
from calibrate import body_velocity
from native_probe import ProbeBatch

CHANNELS=("reward","cost")
METHODS=("physical","implicit_full","implicit_short","random_1","random_2")
FIELDS=("smooth_reward","risk","native_ddr","native_cost","collision","offroad","full_native_ddr",
        "full_native_cost","full_collision","full_offroad")
CONFIG=OUT/"configs/calibrated_phys_params.json"


def torch_array(x, agent):
    return torch.as_tensor(x,device=agent.device)


def setup_observations(rows, data):
    stack=lambda k: np.stack([data[k][r["lane"],r["tick"]] for r in rows])
    obs=stack("obs")
    act=np.stack([data["action"][r["lane"],r["tick"]:r["tick"]+5] for r in rows])
    prior=np.stack([data["action"][r["lane"],r["tick"]-1] if r["tick"] else np.zeros(2,np.float32) for r in rows])
    history=np.array([r["tick"]>0 for r in rows])
    heads=np.array([[r["q_head_0"],r["q_head_1"]] for r in rows])
    return obs,act,prior,history,heads


def directions(agent,wm,obs,base,prior,history,heads,h):
    tensor=lambda x: torch_array(x,agent)
    z=agent.model.encode(tensor(obs),None).detach()
    actions=tensor(base[:,:h]).detach().requires_grad_()
    implicit, _ = objective(agent,z,h,tensor(heads[:,:2]),actions)
    live_reward, live_cost=wm.rollout(tensor(obs),h,gamma=agent.discount,actions=actions.transpose(0,1),
                                    previous=tensor(prior),history=tensor(history))
    terms=(live_reward,-live_cost,implicit[:,0],-implicit[:,1],implicit[:,2],-implicit[:,3])
    grads=[torch.autograd.grad(result.sum(),actions,retain_graph=i<len(terms)-1)[0].cpu().numpy()
           for i,result in enumerate(terms)]
    out={}
    for ci,c in enumerate(CHANNELS):
        out[c]={key:grads[2*i+ci] for i,key in enumerate(METHODS[:3])}
        for ri,key in enumerate(METHODS[3:]):
            # A reproducible independent stream per anchor and horizon.
            out[c][key]=np.stack([np.random.default_rng(20261201+id0*31+h*997+ri*10001+ci*100003)
                         .standard_normal((h,2)) for id0 in heads[:,2]]).astype(np.float32)
    return out


def matched(base, dirs, d):
    norm=np.linalg.norm(dirs.reshape(dirs.shape[0],dirs.shape[1],-1),axis=-1)
    unit=dirs/np.maximum(norm[:,:,None,None],1e-12)
    raw=np.stack((base+d*unit,base-d*unit))
    clipped=np.clip(raw,-1.,1.)
    before=clipped-base
    length=np.linalg.norm(before.reshape(2,len(dirs),base.shape[0],-1),axis=-1)
    common=length.min(axis=1)
    valid=(norm>1e-10).all(0) & (common.min(0)>=.10*d)
    ratio=np.where(valid[None,None,:],common[:,None,:]/np.maximum(length,1e-12),0.)
    reached=base+ratio[...,None,None]*before
    close=np.linalg.norm((reached-base).reshape(2,len(dirs),base.shape[0],-1),axis=-1)
    assert np.max(np.ptp(close,axis=1))<=1e-6
    return reached.astype(np.float32), (raw!=clipped).reshape(2,len(dirs),base.shape[0],-1).any(axis=(0,3)),valid,common


@torch.no_grad()
def values(agent,wm,obs,seq,prior,history,heads):
    tensor=lambda x: torch_array(x,agent)
    r,c=wm.rollout(tensor(obs),seq.shape[1],gamma=agent.discount,actions=tensor(seq.transpose(1,0,2)),
                   previous=tensor(prior),history=tensor(history))
    z=agent.model.encode(tensor(obs),None)
    original,_=objective(agent,z,seq.shape[1],tensor(heads),tensor(seq))
    return torch.column_stack((r,-c,original[:,0],-original[:,1],original[:,2],-original[:,3])).cpu().numpy()


@torch.no_grad()
def native(agent,wm,env,slots,libc,rng,seq,prior,history,*,tail=True):
    restore(env,slots,libc,rng)
    selected=np.asarray(list(slots))
    all_alive=np.zeros(env.size,bool)
    all_alive[selected]=True
    previous=np.zeros((env.size,2),np.float32)
    previous[selected]=prior
    has=np.zeros(env.size,bool)
    has[selected]=history
    results=np.zeros((env.size,len(FIELDS)),np.float64)
    action=np.zeros((env.size,2),np.float32)
    checksum=sha256()
    h=seq.shape[1]
    for j in range(env.max_steps if tail else h):
        env.dense.record=j<h
        alive=np.flatnonzero(all_alive)
        if not len(alive):
            break
        if j<h:
            action[selected]=seq[:,j]
        else:
            obs=torch_array(env.obs[alive],agent)
            action[alive]=mean_actor(agent,agent.model.encode(obs,None)).cpu().numpy()
        pre=env.obs[alive].copy()
        nxt,rew,term,trunc=env.step(action,all_alive)
        ev=env.stats["event"][alive].copy()
        if j<h:
            after,motion=env.dense.post[alive],env.dense.motion[alive]
            if (env.dense.marker[alive]<=0).any():
                raise RuntimeError("Native observer did not capture the action's physical result")
            args=(pre,after,action[alive],previous[alive],has[alive],body_velocity(motion))
            sm,risk=wm.costs(*(torch_array(x,agent) for x in args))
            results[alive,0]+=agent.discount**j*sm.cpu().numpy()/h
            results[alive,1]+=agent.discount**j*risk.cpu().numpy()/h
            results[alive,2]+=agent.discount**j*rew[alive]
            results[alive,3]+=agent.cost_discount**j*(ev!=0)
            results[alive,4]=np.maximum(results[alive,4],ev==1)
            results[alive,5]=np.maximum(results[alive,5],ev==2)
        results[alive,6]+=agent.discount**j*rew[alive]
        results[alive,7]+=agent.cost_discount**j*(ev!=0)
        results[alive,8]=np.maximum(results[alive,8],ev==1)
        results[alive,9]=np.maximum(results[alive,9],ev==2)
        checksum.update(nxt[alive].tobytes())
        checksum.update(rew[alive].tobytes())
        checksum.update(ev.tobytes())
        previous[alive]=action[alive]
        has[alive]=True
        all_alive &= ~(term|trunc)
    env.dense.record=True
    if tail and all_alive.any():
        raise RuntimeError("Native branch ran past a goal or timeout")
    return results[selected], checksum.hexdigest()


def reference_gradient(agent,wm,env,slots,libc,rng,base,prior,history,eps):
    """Coordinate finite differences of the same smooth objectives in true C."""
    n,h,_=base.shape
    true=np.zeros((2,n,h,2))
    for i in range(h):
        for j in range(2):
            plus,minus=base.copy(),base.copy()
            plus[:,i,j]=np.minimum(plus[:,i,j]+eps,1.)
            minus[:,i,j]=np.maximum(minus[:,i,j]-eps,-1.)
            p,_=native(agent,wm,env,slots,libc,rng,plus,prior,history,tail=False)
            m,_=native(agent,wm,env,slots,libc,rng,minus,prior,history,tail=False)
            true[:,:,i,j]=((p[:,:2]-m[:,:2])/((plus[:,i,j]-minus[:,i,j])[:,None])).T
            true[1,:,i,j]*=-1
    return true


def cosine(a,b):
    x,y=a.reshape(len(a),-1),b.reshape(len(b),-1)
    norm=np.linalg.norm(x,axis=1)*np.linalg.norm(y,axis=1)
    return np.divide((x*y).sum(-1),norm,out=np.full(len(a),np.nan),where=norm>1e-15)


def as_number(x):
    return float(x) if np.isfinite(x) else None


def run_block(agent,wm,env,slots,rows,data,libc,rng,delta):
    rows_by_lane={r["lane"]:r for r in rows}
    rows=[rows_by_lane[i] for i in slots]
    obs,actual,prior,has,heads=setup_observations(rows,data)
    if not np.array_equal(obs,env.obs[list(slots)]):
        # Slots have independently archived times, so compare each captured row.
        assert np.array_equal(obs,np.stack([s["obs"] for s in slots.values()]))
    draw_heads=np.column_stack((heads,[r["state_id"] for r in rows]))
    outputs=[]
    for h in HORIZONS:
        base=actual[:,:h]
        grad=directions(agent,wm,obs,base,prior,has,draw_heads,h)
        starting=wm.active(torch_array(obs,agent)).cpu().numpy()
        ref,signature=native(agent,wm,env,slots,libc,rng,base,prior,has)
        true=reference_gradient(agent,wm,env,slots,libc,rng,base,prior,has,delta/2)
        for ci,c in enumerate(CHANNELS):
            gradients=np.stack([grad[c][m] for m in METHODS])
            projected,clipped,valid,radius=matched(base,gradients,delta)
            valid &= starting
            for mi,m in enumerate(METHODS):
                dp,dm=projected[:,mi]
                p,_=native(agent,wm,env,slots,libc,rng,dp,prior,has)
                q,_=native(agent,wm,env,slots,libc,rng,dm,prior,has)
                modeled=values(agent,wm,obs,dp,prior,has,heads)-values(agent,wm,obs,dm,prior,has,heads)
                measured=(p[:,ci]-q[:,ci])*(1 if ci==0 else -1)
                model_col={"physical":ci,"implicit_full":2+ci,"implicit_short":4+ci}.get(m,ci)
                angle=cosine(gradients[mi],true[ci])
                linear=(gradients[mi]*(dp-dm)).sum((1,2))
                for i,r in enumerate(rows):
                    row=dict(state_id=r["state_id"],scenario_id=r["scenario_id"],target_track_id=r["target_track_id"],
                             stratum=r["stratum"],horizon=h,delta=delta,channel=c,method=m,valid=bool(valid[i]),
                             clipped=bool(clipped[mi,i]),start_incident=bool(obs[i,5]),start_active=bool(starting[i]),
                             realized_plus_norm=float(radius[0,i]) if valid[i] else 0.,
                             realized_minus_norm=float(radius[1,i]) if valid[i] else 0.,
                             source_gradient_norm=float(np.linalg.norm(gradients[mi,i])),
                             native_gradient_norm=float(np.linalg.norm(true[ci,i])),
                             true_cosine=as_number(angle[i]),model_linear=float(linear[i]),
                             model_fd=float(modeled[i,model_col]),same_physical_fd=float(modeled[i,ci]),
                             same_native_fd=float(measured[i]))
                    for k, name in enumerate(FIELDS):
                        row.update({f"{v}_{name}":float(x[i,k]) for v,x in (("plus",p),("minus",q),("base",ref))})
                    outputs.append(row)
        duplicate,new_signature=native(agent,wm,env,slots,libc,rng,base,prior,has)
        if signature!=new_signature or not np.array_equal(ref,duplicate):
            raise RuntimeError("Native control replay changed after snapshot restore")
    return outputs


def main():
    settings=read(CONFIG)
    anchors=read_anchors()
    agent,_=model()
    wm=physical(settings,agent.device)
    blocks=defaultdict(list)
    for r in anchors:
        blocks[r["offset"]].append(r)
    network=None
    collected,checks=[],[]
    for offset,rows in sorted(blocks.items()):
        cached=OUT/f"results/branches-{offset:03}.json"
        if cached.exists():
            part=read(cached)
            collected.extend(part["rows"])
            checks.append(part["check"])
            continue
        with np.load(DIAG/f"raw/validation-{offset:03}.npz") as f:
            base=dict(f)
        rng_copy(base["rng_before"].tobytes())
        env=ProbeBatch(agent.cfg.drive_validation_dir,len(base["map_id"]),EVAL_SEED,
                       agent.cfg.drive_workers,map_ids=base["map_id"].tolist(),network=network,evaluation=True)
        try:
            network=env.network
            slots,oerr,rerr=collect_slots(env,base,rows)
            rows_for_block=run_block(agent,wm,env,slots,rows,base,rng_copy(),
                                     env.rng.bit_generator.state,settings["delta"])
            check=dict(offset=offset,observations_max_error=oerr,ddr_max_error=rerr,
                       anchors=len(rows),identical_control_branches=len(rows)*3)
            dump(cached,dict(rows=rows_for_block,check=check))
            collected.extend(rows_for_block)
            checks.append(check)
        finally:
            env.close()
        print(f"Paired physical/native branches {len(collected)//30}/80 validation anchors",flush=True)
    write_csv(OUT/"results/paired_gradients.csv",collected)
    dump(OUT/"results/snapshot_checks.json",checks)


if __name__=="__main__":
    main()
