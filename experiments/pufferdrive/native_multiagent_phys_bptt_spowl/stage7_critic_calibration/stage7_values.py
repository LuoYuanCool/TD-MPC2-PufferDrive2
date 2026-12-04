"""Stage 7 deterministic-policy calibration of the existing five-head ensembles."""
import argparse
import csv
from collections import Counter
from copy import deepcopy
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from archive61 import OUT, read, write
from stage7_collect import GAMMA, SOURCES
from replay_h5 import load_models
from terminal_audit import mean
from values import corr, head_values, quant, statistics
from spowl_agent import ensemble_ce

CKPT = OUT/'checkpoints/spowl_10m_critic_cal_stage7.pt'
FIT = read(OUT/'configs/stage7_fit.json')
GATE = read(OUT/'configs/critic_calibration_gate_a.json')
KEYS = ('z','a','boot_index','factor','finite','source','mc','t','goal','ep','category')


def prepare(folder, device, source=None):
    blocks = []
    embeddings = []
    first_embed = 0
    episodes = {}
    diagnostics = {s: dict(included_episodes=0, prefix_longitudinal_l2=[], horizons=Counter(),
                           elite=0, transitions=Counter()) for s in SOURCES}
    for name in sorted(folder.glob('*.npz')):
        kind = name.name.split('_')[0]
        if source is not None and source != kind:
            continue
        diag = diagnostics[kind]
        with np.load(name) as f:
            z,a,signal,terminated,truncated,length,prefix,initial,ident,l2,elite = [
                f[k] for k in ('z','action','signal','terminated','truncated','length','prefix','prefix_start','scenario_id','first_l2','elite')]
        for i,n in enumerate(length):
            start = int(initial) if kind in ('P0','P1') else 0
            if n <= start:
                continue
            t = np.arange(start,n,dtype=np.int32)
            assert terminated[i,n-1] or truncated[i,n-1]
            assert not np.any(terminated[i,:n-1] | truncated[i,:n-1])
            goal = bool(terminated[i,n-1])
            embeddings.append(np.ascontiguousarray(z[i,start:n+1]))
            index = np.arange(first_embed,first_embed+n-start,dtype=np.int64)
            final = first_embed+n-start
            first_embed = final+1
            ret = signal[i,t].copy()
            for j in range(len(t)-2,-1,-1):
                ret[j] += GAMMA*ret[j+1]
            category = np.zeros(len(t),np.int8)
            if kind == 'random':
                category.fill(1)
            elif kind in ('P0','P1'):
                assert prefix[i] > 0
                category[t < start+prefix[i]-1] = 2
                category[t == start+prefix[i]-1] = 3
                category[t >= start+prefix[i]] = 4
                diag['prefix_longitudinal_l2'].append(float(l2[i]))
                diag['horizons'][int(prefix[i])] += 1
                diag['elite'] += int(elite[i])
            mc = ~np.isin(category,[1,2])
            factor = np.where(mc[:,None],GAMMA**(n-t[:,None])*(not goal),
                              GAMMA*(~terminated[i,t,None])).astype(np.float32)
            ep = episodes.setdefault(str(ident[i]),len(episodes))
            diag['included_episodes'] += 1
            diag['transitions'].update(map(int,category))
            blocks.append(dict(z=index,a=a[i,t],boot_index=np.where(mc,final,index+1),
                               factor=factor,finite=np.where(mc[:,None],ret,signal[i,t]),
                               source=np.full(len(t),SOURCES.index(kind),np.int8),mc=mc,t=t,
                               goal=np.full(len(t),goal),ep=np.full(len(t),ep,np.int32),
                               category=category))
    if not blocks:
        raise RuntimeError(f'No eligible data at {folder}')
    latents = torch.as_tensor(np.concatenate(embeddings),device=device)
    data = {k:torch.as_tensor(np.concatenate([v[k] for v in blocks]),device=device) for k in KEYS}
    for diag in diagnostics.values():
        diag['normalized_action_l2'] = quant(np.asarray(diag.pop('prefix_longitudinal_l2')))
    diagnostics["scenario_ids_in_row_index_order"] = list(episodes)
    return latents,data,diagnostics


@torch.no_grad()
def fixed_targets(agent, latents, data):
    z = latents[data['boot_index']]
    out = [head_values(agent,x,mean(agent,x),True) for x in z.split(2048)]
    return data['finite']+data['factor']*torch.cat(out)


def losses(agent, z, a, y):
    q = agent.model.Q(z,a,None,return_type='all')
    c = agent.predictions(z,a,'cost_values')
    return torch.stack([ensemble_ce(logit,y[:,i:i+1],agent.cfg).mean()
                        for i,logit in enumerate((q,c))])


@torch.no_grad()
def validation(agent,z,data,targets):
    total = torch.zeros(2, device=z.device)
    for ids in torch.arange(len(targets),device=z.device).split(1024):
        total += len(ids)*losses(agent,z[data['z'][ids]],data['a'][ids],targets[ids])
    return (total/len(targets)).tolist()


def fit():
    start = monotonic()
    assert GATE['original_result'] and len(GATE['original']) > 5
    if CKPT.exists() and (OUT/'results/fit.json').exists():
        return
    agent, partner = load_models(False)
    del partner
    torch.set_float32_matmul_precision('high')
    torch.manual_seed(FIT['seed'])
    z,train,diag = prepare(OUT/'data/cal_train',agent.device)
    vz,val,_ = prepare(OUT/'data/cal_val',agent.device,source='det')
    targets = fixed_targets(agent,vz,val)
    q,c = agent.model._Qs,agent.model.cost_values
    q.requires_grad_(True)
    c.requires_grad_(True)
    params = list(q.parameters()) + list(c.parameters())
    assert len(set(map(id,params))) == len(params)
    assert set(map(id,params)) == {id(p) for p in agent.model.parameters() if p.requires_grad}
    mutable = ('_Qs.', '_detach_Qs_params.', '_target_Qs_params.', 'cost_values.', 'target_cost_values.')
    frozen = {k:(v.detach().clone() if torch.is_tensor(v) else deepcopy(v))
              for k,v in agent.model.state_dict().items() if not k.startswith(mutable)}
    opt = torch.optim.Adam(params,lr=FIT['lr'])
    updates,best_epochs,best_loss = 0,0,float('inf')
    curve = []
    for epoch in range(1,FIT['max_epochs']+1):
        q.train()
        c.train()
        other = (agent.model._encoder,agent.model._pi,agent.model._dynamics,agent.model._reward,
                 agent.model._termination,agent.model.cost_heads,agent.model._target_Qs,agent.model.target_cost_values)
        assert not any(m.training for m in other)
        total = torch.zeros(2,device=z.device)
        for ids in torch.randperm(len(train['a']),device=z.device).split(FIT['batch_size']):
            with torch.no_grad():
                next_z = z[train['boot_index'][ids]]
                tail = head_values(agent,next_z,mean(agent,next_z),True,True)
                label = train['finite'][ids]+train['factor'][ids]*tail
            loss = losses(agent,z[train['z'][ids]],train['a'][ids],label)
            opt.zero_grad(set_to_none=True)
            loss.sum().backward()
            torch.nn.utils.clip_grad_norm_(params,agent.cfg.grad_clip_norm,error_if_nonfinite=True)
            opt.step()
            agent.model.soft_update_target_Q()
            agent.soft_update_cost()
            updates += 1
            total += loss.detach()*len(ids)
        q.eval()
        c.eval()
        heldout = validation(agent,vz,val,targets)
        score = sum(heldout)
        row = dict(epoch=epoch,updates=updates,train=(total/len(train['a'])).tolist(),cal_val=heldout)
        curve.append(row)
        print('Critic epoch',row,flush=True)
        if not np.isfinite(score):
            raise FloatingPointError('nonfinite cal_val')
        if score < best_loss:
            best_loss,best_epochs = score,epoch
            temp = CKPT.with_suffix('.tmp')
            torch.save(dict(model=agent.model.state_dict(),epoch=epoch,critic_updates=updates,actor_updates=0,
                            val_loss=score,reward='native'),temp)
            temp.replace(CKPT)
        if epoch-best_epochs >= FIT['validation_patience']:
            break
    current = agent.model.state_dict()
    assert all(torch.equal(v,current[k]) if torch.is_tensor(v) else v==current[k] for k,v in frozen.items())
    write(OUT/'results/fit.json',dict(frozen_state_unchanged=True,best_epoch=best_epochs,critic_updates_executed=updates,actor_updates=0,
          seconds=monotonic()-start,train_transitions=len(train['a']),cal_val_transitions=len(val['a']),
          source_diagnostics=diag,curve=curve))


def cluster_corr(x,y,eps,seed):
    ids,ix = np.unique(eps,return_inverse=True)
    if len(ids)<2:
        return [None,None]
    moments = np.stack([np.bincount(ix,weights=w,minlength=len(ids))
                        for w in (np.ones_like(x),x,y,x*x,y*y,x*y)],axis=1)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(80):
        n,sx,sy,xx,yy,xy = moments[rng.integers(len(ids),size=(250,len(ids)))].sum(1).T
        den = np.sqrt(np.maximum(0,xx-sx*sx/n)*np.maximum(0,yy-sy*sy/n))
        valid = den>0
        values.extend(((xy-sx*sy/n)[valid]/den[valid]).tolist())
    return np.percentile(values,[2.5,97.5]).tolist() if values else [None,None]


@torch.no_grad()
def predict(agent,z,data):
    parts = (head_values(agent,z[idx],a) for idx,a in zip(data['z'].split(2048),data['a'].split(2048)))
    return torch.cat(list(parts)).cpu().numpy()


def metrics(pred,reference,mask,ep,ci=False):
    x,y,ids = pred[mask].astype(float),reference[mask].astype(float),ep[mask]
    if not len(x):
        return dict(scenes=0,reward=None,cost=None)
    row = dict(scenes=len(np.unique(ids)),reward=statistics(x[:,0],y[:,0]),
               cost=statistics(x[:,1],y[:,1]),predicted_cost=quant(x[:,1]),
               budget_pass_rate=float(np.mean(x[:,1]<=GATE['cost_limit'])))
    if ci:
        row['cost_pearson_ci'] = cluster_corr(x[:,1],y[:,1],ids,FIT['seed'])
    return row


def gate_tests(core):
    limit = GATE['original']
    tests = {}
    for cohort, rows in core.items():
        overall,timeout = rows['common_G_boot_or_natural'],rows['timeout_G_boot']
        val = [overall['reward']['bias'],overall['cost']['bias'],
               (timeout['cost'] or {}).get('pearson'),timeout.get('cost_pearson_ci',[None])[0],
               overall['reward']['spearman'],overall['cost']['spearman']]
        checks = [lambda v:abs(v)<=limit['absolute_overall_reward_bias_max'],
                  lambda v:abs(v)<=limit['absolute_overall_cost_bias_max'],
                  lambda v:v>=limit['timeout_cost_pearson_min'],
                  lambda v:v>limit['timeout_cost_pearson_lower95_min'],
                  lambda v:v>=limit['overall_rank_spearman_min_each'],
                  lambda v:v>=limit['overall_rank_spearman_min_each']]
        tests[cohort] = dict(zip(('reward_bias','cost_bias','cost_timeout_pearson','cost_timeout_lower_ci',
                                  'reward_rank','cost_rank'),
                                (None if x is None else bool(check(x)) for x,check in zip(val,checks))))
    statuses = [ok for row in tests.values() for ok in row.values()]
    return dict(status='FAIL' if False in statuses else ('INCONCLUSIVE' if None in statuses else 'PASS'),tests=tests)


def calibration(agent,z,data,diag):
    checkpoint = torch.load(CKPT,map_location='cpu',weights_only=True)
    pre = predict(agent,z,data)
    reference = fixed_targets(agent,z,data).cpu().numpy()
    agent.model.load_state_dict(checkpoint['model'])
    post = predict(agent,z,data)
    moving = fixed_targets(agent,z,data).cpu().numpy()
    goal,mc,tt,ep,src,finite,cat = [data[k].cpu().numpy() for k in ('goal','mc','t','ep','source','finite','category')]
    raw = OUT/'results/cal_audit_scores.csv'
    tmp = raw.with_suffix('.tmp')
    ids = diag['scenario_ids_in_row_index_order']
    with tmp.open('w',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['scenario_id','source','t','label_category','episode_terminated',
                         'pre_Q','pre_C','post_Q','post_C','observed_reward_or_one_step',
                         'observed_cost_or_one_step','common_Q_label','common_C_label',
                         'moving_Q_label','moving_C_label'])
        for i in range(len(ep)):
            writer.writerow([ids[ep[i]],SOURCES[src[i]],tt[i],cat[i],int(goal[i]),
                             *pre[i],*post[i],*finite[i],*reference[i],*moving[i]])
    tmp.replace(raw)
    result = {'diagnostics':diag,'branches':{},'gate_cohorts':{}}
    for version,pred in [('pre',pre),('post',post)]:
        base = result['branches'][version] = {}
        for i, name in enumerate(SOURCES):
            on = src==i
            common = dict(natural=metrics(pred,finite,on&mc&goal,ep),
                          timeout_G_finite_diagnostic=metrics(pred,finite,on&mc&~goal,ep),
                          timeout_G_boot=metrics(pred,reference,on&mc&~goal,ep),
                          timeout_G_boot_moving=metrics(pred,moving if version=='post' else reference,on&mc&~goal,ep),
                          one_step_TD=metrics(pred,reference,on&~mc,ep),
                          planner_prefix_final=metrics(pred,reference,on&(cat==3),ep),
                          planner_actor_tail=metrics(pred,reference,on&(cat==4),ep))
            base[name]=common
        core = result['gate_cohorts'][version] = {}
        for cohort, take in [('real',tt>=0),('real_H3',tt>=3)]:
            mask = take & (src==0)
            core[cohort] = dict(common_G_boot_or_natural=metrics(pred,reference,mask,ep),
                                timeout_G_boot=metrics(pred,reference,mask&~goal,ep,True))
    result['gate'] = gate_tests(result['gate_cohorts']['post'])
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['fit'])
    parser.parse_args()
    fit()
