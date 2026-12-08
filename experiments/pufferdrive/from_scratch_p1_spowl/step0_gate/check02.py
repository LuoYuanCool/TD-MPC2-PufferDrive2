"""Native CRN snapshots and empirical joint OOD checks. No optimizer calls."""
from collections import defaultdict
from copy import deepcopy
import random
import sys

import numpy as np
import torch

from assets import (OUT, PHYS, STAGE1, SEED, audit_cache, frozen_partner, master_agent, physical_model,
                    read, saved_replay, stats, write)
from segmented import Segmented, geometry
from calibrate import body_velocity
from native_probe import ProbeBatch
from simulate import capture, restore
from mixed_env import rng_copy
from replay4 import history_np

HS = (1,3,5)
DELTAS = (.05,.10,.20)
FIELDS = ('r_smooth','c_geo','vehicle_clearance','edge_clearance')


def to(x,device):
    return torch.as_tensor(x,device=device)


def transform(o,history,has,a,tau):
    ego=o[:,:8]
    p=o[:,8:225].reshape(-1,31,7)
    valid=p[:,:,3]>1e-6
    row,slot=np.where(valid)
    pp=p[row,slot]
    eh=history[row,slot]
    hist=has[row,slot]
    mover=hist & (abs(pp[:,6])*100<1e-4) & (np.linalg.norm(eh[:,:2],axis=-1)>tau)
    speed=pp[:,6]*100
    dist=np.linalg.norm(pp[:,:2],axis=-1)*50
    relative_vel=pp[:,4:6]*speed[:,None]-np.column_stack((100*ego[row,2],np.zeros(len(row))))
    world=np.column_stack((speed/20,pp[:,2]*3,pp[:,3]*6,dist/50,np.ones(len(dist)),abs(speed)<1e-4))
    pos=pp[:,:2]*50
    closing=-(pos*relative_vel).sum(1)/np.maximum(dist,.01)
    clearance=dist-15*(ego[row,4]+pp[:,3])
    interact=np.column_stack((pp,world,relative_vel,closing,clearance,
            np.clip(clearance/np.maximum(closing,.1),-5,30),a[row],ego[row,2]))
    near=np.where(valid,np.linalg.norm(p[:,:,:2],axis=-1),np.inf).argmin(1)
    keep=valid.any(1)
    closest=np.where(slot==near[row])[0]
    assert len(closest)==int(keep.sum()) and np.array_equal(row[closest],np.flatnonzero(keep))
    sources={'ego':(ego,np.arange(len(o))), 'actions':(a,np.arange(len(o))),
             'partner_effective':(np.column_stack((pp,world)),row),
             'history_eff_mover':(eh[mover],row[mover]),
             'history_eff_nonmover':(eh[hist&~mover],row[hist&~mover]),
             'history_not_eff':(eh[~hist],row[~hist]),
             'partner_interaction':(interact,row),
             'ego_nearest':(np.column_stack((ego[keep],interact[closest],eh[closest],hist[closest],mover[closest])),
                            np.flatnonzero(keep))}
    return sources


def stage1_examples(part):
    folder=STAGE1/'data'/part
    names=('obs','history','has','act')
    source=[np.load(folder/(k+'.npy'),mmap_mode='r') for k in names]
    manifest=read(folder/'manifest.json')
    if isinstance(manifest,dict):
        manifest=manifest.get('rows',manifest.get('windows',manifest.get('samples')))
    assert isinstance(manifest,list) and len(manifest)==len(source[0])
    ids=np.asarray([r['scenario_id'] for r in manifest])
    rng=np.random.default_rng(SEED)
    ix=np.sort(rng.choice(len(ids),min(5000,len(ids)),replace=False))
    o,h,m,a=[v[ix] for v in source]
    return ids[ix],(o[:,0],h,m,a[:,0])


def joint_distance(fit,cal,evaluate,device):
    central=fit.mean(0)
    stdev=fit.std(0)
    stdev=np.maximum(stdev,1e-6)
    ref=(fit-central)/stdev
    covariance=np.cov(ref,rowvar=False)
    ci=np.linalg.inv(covariance+.05*np.eye(covariance.shape[0]))
    ref=to(ref.astype('float32'),device)
    def info(x):
        x=(x-central)/stdev
        maha=np.sqrt(np.maximum(0,np.einsum('ij,jk,ik->i',x,ci,x)))
        distances=[]
        for a in torch.split(to(x.astype('float32'),device),512):
            distances.append(torch.cdist(a,ref).topk(5,largest=False).values.mean(1).cpu().numpy())
        return np.column_stack((maha,np.concatenate(distances)))
    tr=info(cal)
    return tr,np.percentile(tr,99,axis=0),{k:info(v) for k,v in evaluate.items()}


def percentile_summary(a):
    return dict(zip(('p50','p90','p95','p99','max'),map(float,np.percentile(a,[50,90,95,99,100]))))


def analyse_ood(objective,arr,device):
    src,sample=stage1_examples('train')
    hold,hs=stage1_examples('holdout')
    tau=objective.net.tau
    reference=transform(*sample,tau)
    other=transform(*hs,tau)
    rng=np.random.default_rng(SEED+4)
    keys=np.unique(src)
    calibration_keys=set(rng.permutation(keys)[:len(keys)//4])
    query={k:transform(*v,tau) for k,v in arr.items()}
    results={'univariate':{},'joint':{},'training_reference':dict(train_scenes=len(keys),holdout_scenes=len(np.unique(hold)))}
    for block,(train,rows) in reference.items():
        if not len(train):
            continue
        p1,p99=np.percentile(train,[1,99],axis=0)
        avg,sd=train.mean(0),train.std(0)
        denom=np.maximum(sd,1e-6)
        out=results['univariate'][block]={}
        for name,values in [('holdout',other),*query.items()]:
            v,x=values[block]
            if not len(v):
                out[name]={'empty':True}
                continue
            sceneids=hold[x] if name=='holdout' else arr.scene_ids[x]
            if sceneids is None:
                sceneids=np.array([str(i) for i in x])
            mean=v.mean(0); std=v.std(0)
            outside=(v<p1)|(v>p99)
            out[name]=dict(n=len(v),mean_shift=((mean-avg)/denom).tolist(),std_shift=((std-sd)/denom).tolist(),
                outside_by_feature=outside.mean(0).tolist(),outside=stats(outside.mean(1),sceneids))
        if block in ('partner_interaction','ego_nearest'):
            is_cal=np.isin(src[rows],list(calibration_keys))
            fit_idx=np.flatnonzero(~is_cal)
            hold_idx=np.flatnonzero(is_cal)
            fit=train[rng.choice(fit_idx,min(6144,len(fit_idx)),replace=False)]
            cal=train[rng.choice(hold_idx,min(4096,len(hold_idx)),replace=False)]
            pool={name:(value[block][0]) for name,value in [('holdout',other),*query.items()] if len(value[block][0])}
            train_d,threshold,datasets=joint_distance(fit,cal,pool,device)
            result=results['joint'][block]=dict(reference_points=len(fit),threshold_points=len(cal),
                 P99_train=dict(zip(('mahalanobis','knn'),threshold.tolist())),distances={})
            for name,v in datasets.items():
                rows=other[block][1] if name=='holdout' else query[name][block][1]
                ids=hold[rows] if name=='holdout' else arr.scene_ids[rows]
                result['distances'][name]={k:dict(distance=stats(values,ids),fraction_above_training_P99=stats(values>t,ids),
                                                  pooled_quantiles=percentile_summary(values))
                    for k,values,t in zip(('mahalanobis','knn'),v.T,threshold,strict=True)}
    return results


class Query(dict):
    pass


def physical_roll(objective,x,hist,has,prev,prev_has,action,p1):
    net,phys=objective.net,objective.phys
    past,eff,mover=net.initial(x,hist,has,torch.zeros_like(has))
    live=phys.active(x)
    states,history,available,curves=[],[],[],[]
    for k,a in enumerate(action.unbind(0)):
        post,v,past,eff=objective.physical_step(x,a,past,eff,mover,p1)
        r,c=phys.costs(x,post,a,prev,prev_has,v)
        _,gap=geometry(phys,post,v)
        row=torch.cat(((.95**k*r)[:,None],(.997**k*c)[:,None],gap),1)
        curves.append(torch.where(live[:,None],row,row.new_tensor([0,0,50,50])))
        live=(live&~phys.goal(post)).detach()
        x,prev,prev_has=post,a,torch.ones_like(prev_has)
        states.append(post);history.append(past);available.append(eff)
    all_values=torch.stack(curves)
    seq=torch.cat((all_values[:,:,:2].cumsum(0),all_values[:,:,2:].cummin(0).values),2)
    return torch.stack(states),torch.stack(history),torch.stack(available),seq


def restore_rng(state):
    random.setstate(state[0]);np.random.set_state(state[1]);torch.set_rng_state(state[2]);torch.cuda.set_rng_state(state[3])


@torch.no_grad()
def native_roll(env,snap,rng,action,prior,phys):
    slots,libc,local=snap
    restore_rng(rng)
    restore(env,slots,libc,local)
    device=phys.corners.device
    live=np.ones(env.size,bool)
    obs,ids,metrics,events,terms=[],[],[],[],[]
    prev=prior.copy()
    for k,a in enumerate(action):
        pre=env.obs.copy()
        _,_,term,trunc=env.step(a,live)
        assert np.all(env.dense.marker[live]>0)
        post=env.dense.post.copy()
        _,track=env.measure(np.flatnonzero(live))
        v=body_velocity(env.dense.motion.copy())
        args=[to(x,device) for x in (pre,post,a,prev,np.ones(env.size,bool),v)]
        r,c=phys.costs(*args)
        _,gap=geometry(phys,args[1],args[-1])
        val=np.column_stack((r.cpu().numpy()*.95**k,c.cpu().numpy()*.997**k,gap.cpu().numpy()))
        val[~live]=[0.,0.,50.,50.]
        events.append(np.isin(env.stats['event'].copy(),[1,2])&live)
        terms.append(term&live)
        obs.append(post);ids.append(track);metrics.append(val)
        live &= ~(term|trunc)
        prev=a.copy()
    curves=np.asarray(metrics)
    values=np.concatenate((np.cumsum(curves[:,:,:2],0),np.minimum.accumulate(curves[:,:,2:],0)),2)
    return np.asarray(obs),np.asarray(ids),values,np.maximum.accumulate(np.asarray(events),axis=0),np.asarray(terms)


def errors(pred,true,original,after):
    by=[]
    for i in range(len(pred)):
        a=(pred[i,0:2]-true[i,0:2])*200
        by_state=[float(np.linalg.norm(a)),float(abs(pred[i,2]-true[i,2])*100)]
        index={j:k for k,j in enumerate(after[i]) if j>=0}
        p=pred[i,8:225].reshape(31,7)
        q=true[i,8:225].reshape(31,7)
        pairs=[(k,index[j]) for k,j in enumerate(original[i]) if j>=0 and j in index and p[k,3]>1e-6 and q[index[j],3]>1e-6]
        if pairs:
            u,w=np.asarray(pairs).T
            e=50*np.linalg.norm(p[u,:2]-q[w,:2],axis=1)
            v=100*abs(p[u,6]-q[w,6])
            angle=np.arctan2(p[u,5],p[u,4])-np.arctan2(q[w,5],q[w,4])
            by_state+= [float(e.mean()),float(v.mean()),float(abs(np.arctan2(np.sin(angle),np.cos(angle))).mean())]
        else:
            by_state += [np.nan]*3
        by.append(by_state)
    return np.array(by)


def estimate_directions(autograd,real,ids):
    p,q=autograd,real
    complete=np.isfinite(q)
    p,q=np.where(complete,p,0.),np.where(complete,q,0.)
    valid=(np.abs(p)>1e-8)&(np.abs(q)>1e-8)&complete
    cos=np.divide((p*q).sum(1),np.linalg.norm(p,axis=1)*np.linalg.norm(q,axis=1),
                  out=np.full(len(ids),np.nan),where=(np.linalg.norm(p,axis=1)*np.linalg.norm(q,axis=1))>1e-16)
    sign=np.divide(((p*q>0)&valid).sum(1),valid.sum(1),out=np.full(len(ids),np.nan),where=valid.sum(1)>0)
    return dict(cosine=stats(cos,ids),agreement=stats(sign,ids),nondegenerate_components=int(valid.sum()))


def main():
    audit_cache()
    assert (OUT/'check01.json').exists()
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision('highest')
    saved=saved_replay();a=master_agent(saved,5);device=a.device
    net,phys=frozen_partner(device),physical_model(device)
    b=Segmented(a,net,phys)
    manifest=read(PHYS/'stage7_critic_calibration/configs/cal_split.json')['cal_train']
    maps=[r for r in manifest if r['distance']>20][:48]
    assert len(maps)==48 and len({m['scenario_id'] for m in maps})==48
    # Compile only in the Step 0 cache if the existing observer needs a rebuild.
    import native_probe
    from pathlib import Path
    native_probe.OUT=Path(__import__('os').environ['TMPDIR'])/'observer'
    (native_probe.OUT/'build').mkdir(parents=True,exist_ok=True)
    from shutil import copy2
    compiled=PHYS/'build/phys_probe.so'
    copy2(compiled,native_probe.OUT/'build/phys_probe.so')
    (native_probe.OUT/'build/phys_probe.so').touch()
    env=ProbeBatch(a.cfg.drive_map_dir,len(maps),SEED,a.cfg.drive_workers,
                   map_ids=[r['map_id'] for r in maps],evaluation=True)
    ids=np.array([r['scenario_id'] for r in maps])
    assert np.array_equal(ids,[env.identity(i)['scenario_id'] for i in range(env.size)])
    gen=torch.Generator(device=device).manual_seed(SEED+15)
    live=np.ones(len(ids),bool)
    try:
        with torch.no_grad():
            for t in range(4):
                old=env.obs.copy()
                x=to(old,device)
                eps=torch.randn((len(x),2),generator=gen,device=device)
                previous=b.policy(b.Encoder_frozen_params(x),eps)[0].cpu().numpy()
                _,_,term,trunc=env.step(previous,live)
                assert not np.any(live&(term|trunc))
            obs=env.obs.copy()
            _,original=env.measure(range(len(ids)))
            hist,has=history_np(old,obs,previous,live)
            batch=[to(x,device) for x in (obs,hist,has,previous,live)]
            eps=torch.randn((6,len(ids),2),generator=gen,device=device)
            action=b.rollout(*batch,5,eps=eps,record_risk=False).action[:5].detach()
        snap=({i:capture(env,i) for i in range(env.size)},rng_copy(),deepcopy(env.rng.bit_generator.state))
        rng=(random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state())
        truth,actual_indices,true_values,true_events,true_terms=native_roll(env,snap,rng,action.cpu().numpy(),previous,phys)
        comparison=native_roll(env,snap,rng,action.cpu().numpy(),previous,phys)
        duplicate_exact=all(np.array_equal(x,y) for x,y in zip((truth,actual_indices,true_values,true_events,true_terms),comparison,strict=True))
        assert duplicate_exact
        gradients={}
        predicted={}
        paths={}
        for kind in ('P0','P1'):
            u=action.detach().clone().requires_grad_(True)
            state,past,avail,value=physical_roll(b,*batch,u,kind=='P1')
            paths[kind]=(state.detach().cpu().numpy(),past.detach().cpu().numpy(),avail.cpu().numpy())
            predicted[kind]=value.detach().cpu().numpy()
            gradients[kind]={}
            for h in HS:
                values=[]
                for j in range(len(FIELDS)):
                    (g,)=torch.autograd.grad(value[h-1,:,j].sum(),u,retain_graph=True)
                    values.append(g[:h].detach().cpu().numpy().transpose(1,0,2).reshape(len(ids),-1))
                gradients[kind][h]=np.stack(values,axis=1)
        base=action.cpu().numpy()
        statistics={}
        ext={}
        for ds in DELTAS:
            per=np.zeros((5,2,5,len(ids),len(FIELDS)),float)
            for t in range(5):
                for dim in range(2):
                    aplus,aminus=base.copy(),base.copy()
                    aplus[t,:,dim]=np.clip(aplus[t,:,dim]+ds,-1,1)
                    aminus[t,:,dim]=np.clip(aminus[t,:,dim]-ds,-1,1)
                    normal=(abs(base[t,:,dim])+ds)<=1
                    ap=native_roll(env,snap,rng,aplus,previous,phys)[2]
                    am=native_roll(env,snap,rng,aminus,previous,phys)[2]
                    per[t,dim]=(ap-am)/(2*ds)
                    per[t,dim,:,~normal]=np.nan
            for h in HS:
                df=per[:h,:,h-1].transpose(2,3,0,1).reshape(len(ids),len(FIELDS),-1)
                statistics[f'{h}/{ds}']={m:{k:estimate_directions(gg[h][:,j],df[:,j],ids)
                                           for j,k in enumerate(FIELDS)} for m,gg in gradients.items()}
                ext[f'fd{h}_{ds}']=df
            print('CRN coordinate FD complete',ds,flush=True)
        event={}
        for h in HS:
            for ds in DELTAS:
                g=gradients['P1'][h][:,1].reshape(len(ids),h,2).transpose(1,0,2)
                direction=g/(np.linalg.norm(g,axis=(0,2),keepdims=True)+1e-12)
                high=np.clip(base[:h]+ds*direction,-1,1).astype('float32')
                low=np.clip(base[:h]-ds*direction,-1,1).astype('float32')
                ehr=native_roll(env,snap,rng,high,previous,phys)[3][-1]
                elr=native_roll(env,snap,rng,low,previous,phys)[3][-1]
                event[f'{h}/{ds}']=dict(high=stats(ehr,ids),low=stats(elr,ids),
                    high_minus_low=stats(ehr.astype(float)-elr,ids),
                    ordering_accuracy=stats(ehr[ehr!=elr],ids[ehr!=elr]),event_pair_ties=int((ehr==elr).sum()))
        state_errors={}
        by_quantity=('ego_goal_m','ego_speed_mps','partner_position_m','partner_speed_mps','partner_heading_rad')
        for h in HS:
            e0,e1=[errors(paths[m][0][h-1],truth[h-1],original,actual_indices[h-1]) for m in ('P0','P1')]
            pair=np.isfinite(e0)&np.isfinite(e1)
            state_errors[h]={k:{'P0':stats(np.where(pair[:,j],e0[:,j],np.nan),ids),
                                'P1':stats(np.where(pair[:,j],e1[:,j],np.nan),ids),
                                'P1_minus_P0':stats(np.where(pair[:,j],e1[:,j]-e0[:,j],np.nan),ids)}
                             for j,k in enumerate(by_quantity)}
        write('check02_native.json',dict(N_scenes=len(ids),baseline_same=duplicate_exact,scenes=ids.tolist(),
              forecast_errors=state_errors,FD=statistics,discrete_events=event,
              action_fraction_abs_gt_095=float(np.mean(abs(base)>.95)),
              native_termination_count=int(true_terms.sum()),native_branch_steps_upper=48*(62*5+sum(2*h*len(DELTAS) for h in HS)+4)))
        np.savez_compressed(OUT/'check02_native_raw.npz',scenario_id=ids,actions=base,truth=truth,truth_ids=actual_indices,
             truth_values=true_values,truth_events=true_events,obs0=obs,history=hist,has=has,
             P0_prediction=paths['P0'][0],P1_prediction=paths['P1'][0],**ext)
        query=Query()
        query.scene_ids=ids
        query['t0']=(obs,hist,has,base[0])
        with torch.no_grad():
            aa=b.rollout(*batch,5,eps=eps,record_risk=False).action.cpu().numpy()
        for h in HS:
            query[f'H{h}']=(*[x[h-1] for x in paths['P1']],aa[h])
        write('check02_ood.json',analyse_ood(b,query,device))
    finally:
        env.close()


if __name__=='__main__':
    main()
