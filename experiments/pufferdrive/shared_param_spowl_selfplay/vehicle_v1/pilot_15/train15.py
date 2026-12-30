"""Pilot15-P1. Frozen 350K EMA encoder, I Actor and Adam, Pilot10 retention.
check: read-only CPU/GPU parity and gradient test. inspect: validate real P0 data.
Only train performs updates. Each group starts independently from actor.pt.
"""
import argparse
from copy import deepcopy
import csv
import os
from pathlib import Path
import sys
from time import monotonic

os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils import parameters_to_vector as vec, clip_grad_norm_
from frozen import I, get_model, model11

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'out'
model11.env._private_bridge.__globals__['BUILD'] = ROOT/'cache'
sys.path.insert(0,str(I))
from core09 import TRAIN, get, load, mu, pi, save, dump, table, digest

STEPS = 256
DIAG = range(1,STEPS+1,16)


def restore(ck):
    # Adam may alias CPU step tensors, so never reuse the mutable optimizer state.
    w = {k:v.cuda().requires_grad_() for k,v in ck['head'].items()}
    opt = torch.optim.Adam(w.values(),lr=3e-5)
    opt.load_state_dict(deepcopy(ck['optim']))
    assert opt.param_groups[0]['lr']==3e-5
    for i,p in enumerate(w.values()):
        s = opt.state[p]
        assert int(s['step'])==ck['step']==2560
        for k in ('exp_avg','exp_avg_sq'):
            assert torch.equal(s[k].cpu(),ck['optim']['state'][i][k])
    return w,opt


def weights(mid,n,delta,credit,seed):
    mask = np.arange(delta.shape[1])[None,:] < n[:,None]
    assert np.isin(delta[mask],[-1,0,1]).all()
    assert ((credit[mask]>=0)&(credit[mask]<=1)).all()
    b = mask.astype('f')
    c = np.where(mask,1.+delta,0.).astype('f')
    d = np.where(mask,1.+credit,0.).astype('f')
    # The initial branch fails and the complete candidate succeeds.
    assert ((c-b).sum(1)==1).all()
    w = dict(B=b,C=c,D=d)
    for v in w.values():
        v /= v.sum(1,keepdims=True)
        np.testing.assert_allclose(v.sum(1),1.,atol=2e-7)
    w['E'] = d.copy()
    for i,k in enumerate(mid):
        np.random.default_rng([15002,seed,int(k)]).shuffle(w['E'][i,:n[i]])
    np.testing.assert_array_equal(np.sort(d,1),np.sort(w['E'],1))
    return w, mask


def losses(w,z,a,weight,ref,target):
    # Same soft BCE as fit10.py. First average the two axes, then each segment.
    raw = mu(torch.cat([z.flatten(0,1),ref]),w)
    y = torch.cat([a.flatten(0,1),target])
    loss = F.binary_cross_entropy_with_logits(2*raw,(y+1)/2,reduction='none').mean(1)
    d,b = loss.split([weight.numel(),len(ref)])
    demo = (d.reshape_as(weight)*weight).sum(1).mean()
    return demo,b.mean()


def check(name,ck,model,cache):
    # Real archive examples, uniform reduction. This branch never steps an optimizer.
    w,opt = restore(ck)
    u = get(I/name/'data5.pt')
    z,a = u['demo'][:64].cuda(), u['act'][:64].cuda()
    ref,target = cache['ref'][:64].cuda(),cache['ref_act'][:64].cuda()
    with torch.no_grad():
        torch.testing.assert_close(pi(z,w),model._pi(z)[:,:2].tanh(),rtol=1e-5,atol=1e-5)
    d,b = losses(w,z.view(16,4,-1),a.view(16,4,2),z.new_full((16,4),.25),ref,target)
    raw = mu(torch.cat([z,ref]),w)
    l = F.binary_cross_entropy_with_logits(2*raw,(torch.cat([a,target])+1)/2,reduction='none')
    native = (l[:64].mean()+32*l[64:].mean())/33
    score = (d+32*b)/33
    torch.testing.assert_close(native,score)
    grad = lambda x: vec(torch.autograd.grad(x,tuple(w.values())))
    g = grad(score)
    torch.testing.assert_close(g,grad(native),rtol=1e-5,atol=1e-7)
    print(name,'read-only check, Adam',int(opt.state[next(iter(w.values()))]['step']),
          'loss',float(score.detach()),'grad norm',float(g.norm()))


def anchors(seed,cache,skip):
    # pack08 concatenates 8 anchor frames per successful map in original map order.
    with np.load(TRAIN) as train:
        train_ids = train['maps']
        base = np.repeat(train_ids[train['baseline']==0],8)
    assert len(base)==len(cache['ref']) and cache['train_id']==load(TRAIN.parent/'identity.json')['train']
    pool = [get(I/f'{k}{seed}/data{j}.pt') for k,r in [('G',3),('I',6)] for j in range(r)]
    # refresh09.critical emits the half-open interval [failed_handoff,safe_handoff).
    priority = []
    for u in pool:
        m = [r['map_id'] for r in u['lost'] for _ in range(r['failed_handoff'],r['safe_handoff'])]
        assert len(m)==len(u['target'])==len(u['priority'])
        priority.extend(m)
    ids = np.r_[priority,base]
    assert np.isin(ids,train_ids).all()
    z = torch.cat([u['priority'] for u in pool]+[cache['ref']]).cuda()
    a = torch.cat([u['target'] for u in pool]+[cache['ref_act']]).cuda()
    ok = ~np.isin(ids,skip)
    p = np.flatnonzero(ok[:len(priority)])
    r = np.flatnonzero(ok[len(priority):])+len(priority)
    print('priority/reference retained',len(p),len(r),'from',len(priority),len(base))
    return ids,p,r,z,a


def prepare(folder,seed,model,cache):
    skip = []
    for split in ['valid','blind']:
        with (OUT/(split+'.csv')).open(encoding='utf-8-sig') as f:
            skip += [int(r['map_id']) for r in csv.DictReader(f)]
    ids,p,r,ref,target = anchors(seed,cache,skip)
    with (OUT/'train.csv').open() as f:
        train_ids = [int(k['map_id']) for k in csv.DictReader(f)]
    with np.load(folder/'demo.npz') as data:
        mid,n,x,a,delta,credit = (data[k] for k in ('mid','n','x','a','delta','credit'))
    assert len(mid)==len(set(mid))>0 and np.isin(mid,train_ids).all() and not np.isin(mid,skip).any()
    assert n.min()>=1 and n.max()<=40 and x.shape==(len(mid),40,1126) and a.shape==(len(mid),40,2)
    w,mask = weights(mid,n,delta,credit,seed)
    assert np.isfinite(x[mask]).all() and np.abs(a[mask]).max()<=1
    # Remove padding before encoding so padded values cannot affect any supervised loss.
    with torch.no_grad():
        z = torch.zeros((*mask.shape,544),device='cuda')
        z[torch.from_numpy(mask).cuda()] = torch.cat([model.encode(q.cuda(),None)
            for q in torch.from_numpy(x[mask]).float().split(256)])
    a[~mask]=0
    rng = np.random.default_rng([15001,seed])
    # One segment per map. Every complete pass samples each map exactly once.
    order = np.concatenate([rng.permutation(len(mid)) for _ in range((16*STEPS+len(mid)-1)//len(mid))])
    i = order[:16*STEPS].reshape(STEPS,16)
    j = np.column_stack([rng.choice(p,(STEPS,16)),rng.choice(r,(STEPS,48))])
    assert not np.isin(ids[j],skip).any()
    plan = dict(mid=mid,n=n,delta=delta,credit=credit,segment=i,anchor=j,anchor_mid=ids[j],**w)
    return plan,z,torch.from_numpy(a).float().cuda(),ref,target


@torch.no_grad()
def fit(w,z,a,plan,arm,step,progress):
    pred = torch.cat([pi(chunk,w) for chunk in z.flatten(0,1).split(1024)]).reshape_as(a)
    y,p = a.cpu().numpy(),pred.cpu().numpy()
    n,c,d = plan['n'],plan['credit'],plan['delta']
    valid = np.arange(c.shape[1])[None,:]<n[:,None]
    first = np.arange(c.shape[1])[None,:]==0
    err = np.abs(p-y).mean(-1)
    for group,sub in dict(full=valid,entry=first,key=c>0,high=c>=.5,low=(c>0)&(c<.5),
                          zero=c==0,positive=d>0,negative=d<0).items():
        mask = valid & sub
        if not mask.any():
            continue
        selected = mask.any(1)
        per_map = (err*mask).sum(1)[selected]/mask.sum(1)[selected]
        worst = (err*mask).max(1)[selected]
        ax,st = p[mask].T
        ay,sy = y[mask].T
        progress.append(dict(arm=arm,step=step,group=group,maps=int(selected.sum()),frames=len(st),
            map_mae=per_map.mean(),frame_mae=err[mask].mean(),worst_map_mean=worst.mean(),
            max_frame_mae=worst.max(),max_abs=np.abs(p[mask]-y[mask]).max(),
            accel_mae=np.abs(ax-ay).mean(),steer_mae=np.abs(st-sy).mean(),
            steer_abs_mae=np.abs(np.abs(st)-np.abs(sy)).mean(),
            steer_same=(np.sign(st)==np.sign(sy)).mean(),zero_steer_targets=(sy==0).sum(),
            accel_sat=(np.abs(ax)>.95).mean(),steer_sat=(np.abs(st)>.95).mean()))
    return p


def cosine(x,y):
    norm = float(x.norm()*y.norm())
    return float(x@y)/norm if norm else None


def train(folder,arm,ck,plan,z,a,ref,target,progress,steps,grads):
    w,opt = restore(ck)
    params = tuple(w.values())
    initial = vec(params).detach()
    weight = torch.from_numpy(plan[arm]).cuda()
    start = monotonic()
    for step,(i,j) in enumerate(zip(plan['segment'],plan['anchor']),1):
        i,j = torch.from_numpy(i).cuda(),torch.from_numpy(j).cuda()
        opt.zero_grad(set_to_none=True)
        d,b = losses(w,z[i],a[i],weight[i],ref[j],target[j])
        loss = (d+32*b)/33
        if step in DIAG:
            gd = vec(torch.autograd.grad(d/33,params,retain_graph=True))
            gk = vec(torch.autograd.grad(32*b/33,params,retain_graph=True))
        loss.backward()
        if step in DIAG:
            g = vec([p.grad for p in params])
            assert (gd+gk-g).norm()<1e-4*g.norm()
        norm = clip_grad_norm_(params,1.,error_if_nonfinite=True)
        before = vec(params).detach()
        opt.step()
        after = vec(params).detach()
        delta = after-before
        steps.append(dict(arm=arm,step=step,demo=float(d.detach()),keep=float(b.detach()),
                          loss=float(loss.detach()),norm=float(norm),adam=float(delta.norm()),
                          displacement=float((after-initial).norm())))
        if step in DIAG:
            grads.append(dict(arm=arm,step=step,gd=float(gd.norm()),gk=float(gk.norm()),gt=float(g.norm()),
                              cos_dk=cosine(gd,gk),cos_td=cosine(g,gd),cos_tk=cosine(g,gk),
                              dot_dk=float(gd@gk),adam=float(delta.norm()),cos_ad=cosine(delta,-gd),
                              cos_ak=cosine(delta,-gk),cos_at=cosine(delta,-g)))
        if step in (32,64,128,256):
            pred = fit(w,z,a,plan,arm,step,progress)
    assert all(int(s['step'])==2816 for s in opt.state.values())
    head = {k:v.detach().cpu() for k,v in w.items()}
    for k in ('_pi.2.weight','_pi.2.bias'):
        assert torch.equal(head[k][2:],ck['head'][k][2:])
    save(folder/f'{arm}.pt',dict(head=head,optim=opt.state_dict(),step=2816,
                                 parent_id=ck['parent_id'],seed=ck['seed']))
    print(arm,steps[-1],'seconds',monotonic()-start,flush=True)
    return pred


def run(name,mode):
    torch.cuda.set_per_process_memory_fraction(.035)
    torch.use_deterministic_algorithms(True)
    seed = int(name[1:])
    ck = get(I/name/'actor.pt')
    cache = get(I/'data/cache.pt')
    assert ck['seed']==seed and ck['parent_id']==cache['parent_id']
    model = get_model(name).model.requires_grad_(False)
    assert not model.training and not torch.backends.cuda.matmul.allow_tf32
    check(name,ck,model,cache)
    if mode=='check':
        return
    folder = OUT/name
    plan,z,a,ref,target = prepare(folder,seed,model,cache)
    steps,grads,progress = [],[],[]
    pred = {'A':fit({k:v.cuda() for k,v in ck['head'].items()},z,a,plan,'A',0,progress)}
    print(name,'segments',len(plan['mid']),'frames',int(plan['n'].sum()),progress[0])
    if mode=='inspect':
        return
    assert not any((folder/f'{arm}.pt').exists() for arm in 'BCDE')
    np.savez_compressed(folder/'plan.npz',**plan)
    config = dict(source=name,initial_hash=digest(I/name/'actor.pt'),demo_hash=digest(folder/'demo.npz'),
                  optimizer=ck['optim']['param_groups'],seed=seed,steps=STEPS,segment_batch=16,
                  priority=16,reference=48,keep=32,clip=1.,precision='FP32',plan_hash=digest(folder/'plan.npz'))
    dump(folder/'train_config.json',config)
    for arm in 'BCDE':
        pred[arm] = train(folder,arm,ck,plan,z,a,ref,target,progress,steps,grads)
        table(folder/'steps.csv',steps)
        table(folder/'grad.csv',grads)
        table(folder/'fit.csv',progress)
    np.savez_compressed(folder/'pred.npz',target=a.cpu().numpy(),**pred)
    assert config['initial_hash']==digest(I/name/'actor.pt')
    print('finished',name,'peak GPU bytes',torch.cuda.max_memory_allocated())


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('name',choices=['I909','I910','I911'])
    p.add_argument('mode',choices=['check','inspect','train'])
    args=p.parse_args()
    run(args.name,args.mode)
