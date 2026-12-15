"""Train P1 and P2 on matched groups of unique candidate actions. P0 stays frozen."""
from copy import deepcopy
from time import perf_counter
import numpy as np
import torch
from m5 import (STORE,OUT,SEED,CFG,BATCH,read,atomic_write_json,atomic_torch_save,
                task_scores,errors,mc_targets,decode_safety)


def dataset(part):
    first=read(STORE/f'{part}_snapshots.pt')
    n=len(first['records'])
    sample=first['sampling']
    del first
    parts=[read(STORE/f'{part}_fork_{i:04d}.pt') for i in range(0,n,BATCH)]
    data={k:np.concatenate([p[k] for p in parts]) for k in parts[0] if k not in ('rows','seconds')}
    rows=[r for p in parts for r in p['rows']]
    assert [r['snapshot'] for r in rows]==list(range(n))
    keep=data['valid']
    assert (keep.sum(1)>=2).all() and (keep[:,0]).all()
    assert (data['incident'][keep]==(data['cost'][keep]>0)).all()
    assert ((data['incident']+data['safe']+data['clean_timeout'])[keep]==1).all()
    assert all(np.isfinite(v).all() for v in data.values())
    sample.update(maps=len({r['scenario_id'] for r in rows}),snapshots=n,
                  unique_actions=int(keep.sum()),branch_agent_steps=int(data['steps'][keep].sum()),
                  branches_s=sum(v['seconds'] for v in parts))
    return dict(**data,rows=rows,sample=sample)


@torch.no_grad()
def encode(ag,data):
    z=torch.cat([ag.model.encode(x.to(ag.device),None) for x in torch.from_numpy(data['obs']).split(1024)])
    n,m=data['valid'].shape
    a=torch.as_tensor(data['action'],device=ag.device)
    return torch.cat((z[:,None].expand(n,m,-1),a),-1)


@torch.no_grad()
def predict(ag,net,x):
    n,m,_=x.shape
    logits=torch.cat([net(v) for v in x.flatten(0,1).split(1024)],1)
    p,h,q=decode_safety(ag,logits)
    result={k:t.mean(0).view(n,m).cpu().numpy() for k,t in [('P',p),('M',h),('Q',q)]}
    result['M_mix']=result['Q']/np.maximum(result['P'],1.e-20)
    if not all(np.isfinite(a).all() for a in result.values()):
        raise FloatingPointError('Nonfinite safety prediction')
    return result


def fit_member(ag,model,order,features,g,keep):
    net=deepcopy(ag.model.cost_values)
    assert not any(p.requires_grad for p in ag.model.parameters())
    net.params.requires_grad_(True)
    net.train()
    params=list(net.parameters())
    opt=torch.optim.Adam(params,lr=CFG['lr'])
    assert not opt.state and not set(map(id,params)) & set(map(id,ag.model.parameters()))
    torch.manual_seed(SEED)
    tic=perf_counter()
    losses=[]
    a,b=torch.triu_indices(keep.size(1),keep.size(1),offset=1,device=features.device)
    for batch in order:
        valid=keep[batch]
        y=g[batch]
        pairs=valid[:,a]&valid[:,b]
        logits=net(features[batch].flatten(0,1))
        pce,mce=errors(logits,mc_targets(ag,y.reshape(-1,1)))
        prob=logits[...,0].sigmoid().mean(0).view_as(y)
        err=prob-(y>0).float()
        lp=((pce.view_as(y)*valid).sum(-1)/valid.sum(-1)).mean()
        lm=((mce.view_as(y)*valid).sum(-1)/valid.sum(-1)).mean()
        pair=(((err[:,a]-err[:,b]).square()*pairs).sum(-1)/pairs.sum(-1)).mean()
        loss=lp+lm
        if model=='P2': loss=loss+CFG['pair_coef']*pair
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(params,ag.cfg.grad_clip_norm)
        opt.step()
        losses.append(torch.stack([t.detach() for t in (loss,lp,lm,pair,norm)]))
    torch.cuda.synchronize()
    elapsed=perf_counter()-tic
    if not all(int(opt.state[p]['step'])==CFG['updates'] for p in params):
        raise ValueError('Unexpected offline update count')
    history=torch.stack(losses).cpu().numpy()
    if not np.isfinite(history).all(): raise FloatingPointError(model+' fit')
    np.savetxt(OUT/f'{model}_losses.csv',history,delimiter=',',header='loss,p_bce,m_weighted_ce,pair,grad_norm',comments='')
    net.eval().requires_grad_(False)
    summary=dict(seconds=elapsed,updates=len(order),final_64_mean=history[-64:].mean(0).tolist())
    atomic_torch_save(dict(state=net.state_dict(),info=summary,config=CFG), STORE/f'{model}.pt')
    print(model,summary,flush=True)
    return net,summary


def fit(ag):
    total_start=perf_counter()
    train=dataset('train')
    test=dataset('holdout')
    assert {r['scenario_id'] for r in train['rows']}.isdisjoint(r['scenario_id'] for r in test['rows'])
    x=encode(ag,train)
    z=encode(ag,test)
    valid=torch.as_tensor(train['valid'],device=ag.device)
    g=torch.as_tensor(train['cost'],dtype=x.dtype,device=ag.device)
    order=np.random.default_rng(SEED+1).integers(0,len(x),(CFG['updates'],CFG['fit_batch_snapshots']))
    np.save(STORE/'snapshot_order.npy',order)
    order=torch.as_tensor(order,device=ag.device)
    pred={'P0':predict(ag,ag.model.cost_values,z)}
    with torch.no_grad():
        # 93-class joint label indices 90/91 represent collision/off-road first.
        p=torch.cat([task_scores(ag,t[:,:-2],t[:,-2:])[2][:,90:92].sum(-1)
                     for t in z.flatten(0,1).split(1024)])
        pred['T93']={'P':p.view(test['valid'].shape).cpu().numpy()}
    info=dict(train=train['sample'],holdout=test['sample'])
    for key in ('P1','P2'):
        learner,info[key]=fit_member(ag,key,order,x,g,valid)
        pred[key]=predict(ag,learner,z)
        del learner
    assert all(not p.requires_grad and p.grad is None for p in ag.model.parameters())
    info.update(fit_phase_seconds=perf_counter()-total_start,peak_bytes=torch.cuda.max_memory_allocated())
    print(info,flush=True)
    atomic_write_json(OUT/'fit.json',info)
    del test['obs']
    atomic_torch_save(dict(pred=pred,**test),STORE/'heldout.pt')
