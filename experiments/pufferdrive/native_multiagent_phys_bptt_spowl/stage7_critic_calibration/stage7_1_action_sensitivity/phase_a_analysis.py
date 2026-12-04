"""Frozen forward and input-only gradients. Runs only on aligned original inputs."""
import argparse
from itertools import combinations
from pathlib import Path
import json

import numpy as np
import torch

from replay_phase_a import OUT, STAGE, build, mean
from common.math import two_hot_inv
from phase_a_statistics import (Clusters, EPS, binary_metrics, describe, endpoint_variability,
                                interval, number, rank_metrics, variability)

MODELS = ('implicit','P0','P1')
HEADS = ('ensemble',*(f'head_{i+1}' for i in range(5)))
NEAR_ZERO = 1e-6
CHUNK = 512


def inputs(values,agent):
    return torch.as_tensor(values,device=agent.device,dtype=torch.float32)


def merge_heads(x):
    return np.concatenate((x.mean(1,keepdims=True),x),axis=1)


@torch.no_grad()
def score(agent,z,a):
    result = []
    for first in range(0,len(z),CHUNK):
        s = slice(first,first+CHUNK)
        logits = agent.predictions(inputs(z[s],agent),inputs(a[s],agent),'cost_values')
        result.append(two_hot_inv(logits,agent.cfg).squeeze(-1).T.cpu().numpy())
    return merge_heads(np.concatenate(result))


def gradient(agent,z,a):
    """Independent copies of each input let one autograd call return all five head gradients."""
    result = []
    net = agent.model.cost_values
    for first in range(0,len(z),CHUNK):
        s = slice(first,first+CHUNK)
        x = torch.cat((inputs(z[s],agent),inputs(a[s],agent)),dim=-1)
        independent = x.unsqueeze(0).repeat(5,1,1).detach().requires_grad_(True)
        logits = torch.vmap(net._call,(0,0),randomness='error')(net.params,independent)
        values = two_hot_inv(logits,agent.cfg)
        (grad,) = torch.autograd.grad(values.sum(),independent,create_graph=False,retain_graph=False)
        result.append(grad.transpose(0,1).detach().cpu().numpy())
        del values,logits,independent,grad
    return merge_heads(np.concatenate(result))


@torch.no_grad()
def actor(agent,z):
    result = [mean(agent,inputs(z[i:i+CHUNK],agent)).cpu().numpy()
              for i in range(0,len(z),CHUNK)]
    return np.concatenate(result)


def scene_std(groups,data):
    w = 1./groups.counts[groups.ix]/groups.n
    x = data.astype('float64')
    avg = w@x
    return np.sqrt(w@((x-avg)**2))


def stencil(center,sigma):
    step = np.vstack((np.zeros((1,2)),np.diag(sigma*.5),-np.diag(sigma*.5)))
    return np.clip(center[:,None,:]+step[None],-1.,1.).astype('float32')


def cosine(x,y):
    u,v = np.linalg.norm(x,axis=-1),np.linalg.norm(y,axis=-1)
    c = np.full_like(u,np.nan,dtype='float64')
    on = (u>=NEAR_ZERO)&(v>=NEAR_ZERO)
    c[on] = np.clip(np.sum(x[on]*y[on],axis=-1)/(u[on]*v[on]),-1,1)
    return c,on


def ablation_metrics(groups,values,grad,sd_z,sd_a):
    q = {}
    norm_a = np.linalg.norm(grad[:,:,-2:],axis=-1)
    ga = np.linalg.norm(grad[:,:,-2:]*sd_a,axis=-1)/np.sqrt(2)
    gz = np.linalg.norm(grad[:,:,:-2]*sd_z,axis=-1)/np.sqrt(grad.shape[-1]-2)
    for i,name in enumerate(HEADS):
        q[name] = variability(groups,values[:,:,i])
        for metric,v in [('g_a',ga[:,i]),('g_z',gz[:,i]),('R_g',ga[:,i]/(gz[:,i]+EPS)),
                         ('near_zero_action_grad',norm_a[:,i]<NEAR_ZERO)]:
            q[name][metric] = groups.average(v)
    q['ensemble']['head_prediction_std'] = groups.average(values[:,:,1:].std(axis=2).mean(1))
    q['ensemble']['head_center_cosine'] = {}
    for i,j in combinations(range(1,6),2):
        c,valid = cosine(grad[:,i,-2:],grad[:,j,-2:])
        q['ensemble']['head_center_cosine'][f'{i}-{j}'] = (c,valid)
    return q


def paired_action(groups,q0,q1,grad0,grad1,quantiles=False):
    result = {}
    for i,name in enumerate(HEADS):
        base = q0[name]
        after = q1[name]
        out = result[name] = {k:describe(v,after[k]) for k,v in base.items() if k!='head_center_cosine'}
        c,valid = cosine(grad0[:,i,-2:],grad1[:,i,-2:])
        cm = groups.average(c)
        out['pre_post_action_gradient_cosine'] = dict(mean=number(cm[0]),mean_ci=interval(cm),
                                                       unavailable_pairs=int((~valid).sum()))
        if quantiles:
            out['pre_post_action_gradient_cosine']['quantiles'] = groups.distribution(c,[.10,.25,.50,.75,.90])
    out = result['ensemble']['head_pair_cosines'] = {}
    for k,(a,m) in q0['ensemble']['head_center_cosine'].items():
        b,n = q1['ensemble']['head_center_cosine'][k]
        ok = m&n
        out[k] = describe(groups.average(a,ok),groups.average(b,ok))
        out[k]['joint_valid'] = int(ok.sum())
    return result


def evaluate_action(pre,post,ids,z,center,actions,sd_a,raw,name,reference_groups=None):
    g = Clusters(ids)
    scales = g if reference_groups is None else reference_groups
    sd_z = scene_std(scales,z)
    a = actions.reshape(-1,2)
    samples = []
    grads = []
    q = []
    for agent in (pre,post):
        samples.append(score(agent,np.repeat(z,actions.shape[1],axis=0),a).reshape(len(z),actions.shape[1],6))
        grads.append(gradient(agent,z,center))
        q.append(ablation_metrics(g,samples[-1],grads[-1],sd_z,sd_a))
    raw.update({name+'_scores':np.stack(samples),name+'_grad_z_action':np.stack(grads),
                name+'_ids':ids,name+'_a_center':center,name+'_actions':actions,name+'_z_sigma':sd_z})
    out = paired_action(g,*q,*grads,quantiles=True)
    return out


def candidate_action(pre,post,ids,z,a,sd_a,raw):
    groups = Clusters(ids)
    samples,grads,stats = [],[],[]
    sd_z = scene_std(groups,z)
    expanded = []
    for agent in (pre,post):
        p = score(agent,z,a)
        grad = gradient(agent,z,a)
        samples.append(p)
        grads.append(grad)
        tmp = {}
        action_norm = np.linalg.norm(grad[:,:,-2:],axis=-1)
        ga = np.linalg.norm(grad[:,:,-2:]*sd_a,axis=-1)/np.sqrt(2)
        gz = np.linalg.norm(grad[:,:,:-2]*sd_z,axis=-1)/np.sqrt(512)
        from phase_a_statistics import weighted_scene_median
        for i,name in enumerate(HEADS):
            within = groups.per((p[:,i]-groups.per(p[:,i])[groups.ix])**2)
            state = groups.per(p[:,i])
            v_a = groups.scene_mean(within)
            v_z = np.maximum(0,groups.scene_mean(state**2)-groups.scene_mean(state)**2)
            tmp[name] = dict(S_a_mean=groups.scene_mean(np.sqrt(within)),
                             S_a_median=weighted_scene_median(groups,np.sqrt(within)),
                             V_action=v_a,V_state=v_z,R_action=v_a/(v_a+v_z+EPS),
                             S_a_over_state_std=np.divide(groups.scene_mean(np.sqrt(within)),np.sqrt(v_z)+EPS),
                             g_a=groups.average(ga[:,i]),g_z=groups.average(gz[:,i]),
                             R_g=groups.average(ga[:,i]/(gz[:,i]+EPS)),
                             near_zero_action_grad=groups.average(action_norm[:,i]<NEAR_ZERO))
        tmp['ensemble']['head_prediction_std'] = groups.average(p[:,1:].std(1))
        tmp['ensemble']['head_center_cosine'] = {f'{i}-{j}':cosine(grad[:,i,-2:],grad[:,j,-2:])
                                                  for i,j in combinations(range(1,6),2)}
        stats.append(tmp)
    raw['K1_scores'] = np.stack(samples)
    raw['K1_grad_z_action'] = np.stack(grads)
    return paired_action(groups,*stats,*grads,quantiles=True),samples


def compare_sets(a,b):
    return {k:describe(v,b[k]) for k,v in a.items()}


def evaluate_query(ids,pred,true,label,budget):
    groups = Clusters(ids)
    metrics,counts = [],[]
    for x in pred:
        r = rank_metrics(groups,x,true)
        b,c = binary_metrics(groups,x,label,budget)
        metrics.append(r|b|endpoint_variability(groups,x))
        counts.append(c)
    return dict(scenes=groups.n,candidates=len(ids),metrics=compare_sets(*metrics),counts=dict(zip(('pre','post'),counts))),metrics


def perturbation(pre,post,ids,z0,z_h,a0,action,budget,raw,name):
    groups = Clusters(ids)
    quantities = []
    changes = []
    for agent in (pre,post):
        base = score(agent,z0,a0)
        act = score(agent,z0,action)-base
        state = score(agent,z_h,a0)-base
        changes.append(np.stack((act,state),axis=-1))
        quantities.append({i:{'signed_action':groups.average(act[:,j]),
                               'signed_state':groups.average(state[:,j]),
                               'abs_action':groups.average(abs(act[:,j])),
                               'abs_state':groups.average(abs(state[:,j]))}
                          for j,i in enumerate(HEADS)})
    raw[name+'_finite_deltas'] = np.stack(changes)
    return {n:compare_sets(quantities[0][n],quantities[1][n]) for n in HEADS}


def load_deterministic():
    values = []
    mates = {h:[] for h in (3,5)}
    for f in sorted((STAGE/'data/cal_audit').glob('det_*.npz')):
        with np.load(f) as a:
            z,length,identity = a['z'],a['length'],a['scenario_id']
        for row,n,sid in zip(z,length,identity):
            values.append((np.full(n,sid),row[:n]))
            for h in mates:
                if n>h:
                    mates[h].append((np.full(n-h,sid),row[:n-h],row[h:n]))
    stack = lambda collection: tuple(np.concatenate(v) for v in zip(*collection))
    return stack(values),{h:stack(rows) for h,rows in mates.items()}


def det_crosscheck(pre,post,sd_a):
    raw = {}
    out = {}
    budget = float(pre.model.cost_limit)
    (det_ids,det_z),det_pairs = load_deterministic()
    det_a = actor(pre,det_z)
    out['det_metadata'] = dict(scenes=len(np.unique(det_ids)),states=len(det_ids))
    out['det_grid'] = evaluate_action(pre,post,det_ids,det_z,det_a,stencil(det_a,sd_a),sd_a,raw,'det_grid')
    for t,(ss,za,zb) in det_pairs.items():
        a = actor(pre,za)
        shifted = stencil(a,sd_a)[:,1]
        out[f'det_perturbation_H{t}'] = perturbation(pre,post,ss,za,zb,a,shifted,budget,raw,f'det_H{t}')
    (OUT/'det_crosscheck.json').write_text(json.dumps(out,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    np.savez_compressed(OUT/'det_crosscheck_inputs.npz',**raw)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--device',default='cpu')
    p.add_argument('--det-only',action='store_true')
    args = p.parse_args()
    device = torch.device(args.device)
    align = json.loads((OUT/'replay_alignment.json').read_text())
    if not args.det_only:
        assert max(max(v) for v in align['maximum'].values())<1e-4, 'Original score alignment gate failed'
    torch.set_num_threads(6 if device.type=='cpu' else 1)
    torch.set_float32_matmul_precision('highest')
    pre,post,_,_ = build(device)
    data = dict(np.load(OUT/'replayed_candidate_tensors.npz'))
    rows = json.loads((OUT/'replayed_candidate_index.json').read_text())
    ids,h,timeout = [np.asarray([r[n] for r in rows]) for n in ('scenario_id','horizon','timeout')]
    cost,true,prefix = [np.array([r[n][1] for r in rows]) for n in ('observed_value','common_value','prefix_contribution')]
    first = np.array([r['prefix'][0] for r in rows],dtype='float32')
    k1 = h==1
    assert len(np.unique(ids[k1]))==48
    sd_a = scene_std(Clusters(ids[k1]),first[k1])
    if args.det_only:
        det_crosscheck(pre,post,sd_a)
        return
    budget = float(pre.model.cost_limit)
    raw = {}
    result = dict(bootstrap_replicates=20000,action_sigma=sd_a.tolist(),action_zero_threshold=NEAR_ZERO,budget=budget,
                  scheme='Equal scenario weights. Candidate observations remain paired in all resamples. Hypotheses remain descriptive.')
    out = result['A1'] = {}
    out['K1_real_candidates'],s = candidate_action(pre,post,ids[k1],data['z0'][k1],first[k1],sd_a,raw)
    label = np.where(cost[k1]>0,1,np.where(timeout[k1],-1,0))
    out['K1_ordering'],_ = evaluate_query(ids[k1],[x[:,0] for x in s],true[k1],label,budget)
    _,indices = np.unique(ids[k1],return_index=True)
    example = np.flatnonzero(k1)[indices]
    anchors = data['actor0'][example]
    common = stencil(np.broadcast_to(np.median(first[k1],axis=0),anchors.shape),sd_a)
    out['K1_common_grid'] = evaluate_action(pre,post,ids[example],data['z0'][example],
                                          anchors,common,sd_a,raw,'K1_common_grid')
    det = OUT/'det_crosscheck.json'
    if det.exists():
        out.update(json.loads(det.read_text()))
    else:
        out.update(det_crosscheck(pre,post,sd_a))
    a2 = result['A2'] = {}
    for k in (3,5):
        on = (h==k)&data['real_valid']
        sc,now = ids[on],data['z0'][on]
        end,control,start = [data[key][on] for key in ('real','action_real','actor0')]
        observed_tail = (cost[on]-prefix[on])/.997**k
        common_tail = (true[on]-prefix[on])/.997**k
        labels = np.where(observed_tail>1e-12,1,np.where(timeout[on],-1,0))
        store = a2[str(k)] = {}
        out[f'finite_perturbation_H{k}'] = perturbation(pre,post,sc,now,end,start,first[on],budget,raw,f'K{k}')
        pred = [score(agent,end,control) for agent in (pre,post)]
        store['A2.1'],_ = evaluate_query(sc,[x[:,0] for x in pred],common_tail,labels,budget)
        store['A2.1']['heads'] = evaluate_action(pre,post,sc,end,control,stencil(control,sd_a),sd_a,raw,f'H{k}_real')
        for label in ('A2.2','A2.3'):
            family = store[label] = {}
            stats = {}
            for i,mode in enumerate(MODELS):
                z = data['pred'][on,i]
                a = control if label=='A2.2' else actor(pre,z)
                pred = [score(agent,z,a) for agent in (pre,post)]
                family[mode],stats[mode] = evaluate_query(sc,[x[:,0] for x in pred],common_tail,labels,budget)
                family[mode]['heads'] = evaluate_action(pre,post,sc,z,a,stencil(a,sd_a),sd_a,raw,f'H{k}_{label}_{mode}')
            family['P1_minus_P0'] = {
                v:{key:dict(delta=number((b[key]-a[key])[0]),ci=interval(b[key]-a[key])) for key in a}
                for v,a,b in zip(('pre','post'),stats['P0'],stats['P1'])}
        family = store['A2.4'] = {}
        g = Clusters(sc)
        states = {'real':end}|{m:data['pred'][on,i] for i,m in enumerate(MODELS)}
        for mode,z in states.items():
            family[mode] = {}
            for ref,a in [('actor_z0',start),('zero',np.zeros_like(start))]:
                x,y = [score(agent,z,a) for agent in (pre,post)]
                family[mode][ref] = {n:compare_sets(endpoint_variability(g,x[:,j]),endpoint_variability(g,y[:,j]))
                                     for j,n in enumerate(HEADS)}
                raw[f'H{k}_reference_{mode}_{ref}'] = np.stack((x,y))
        print('A2',k,'matched endpoints',int(on.sum()),flush=True)
    outpath = OUT/'phase_a_metrics.json'
    outpath.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    np.savez_compressed(OUT/'phase_a_per_input.npz',**raw)


if __name__=='__main__':
    main()
