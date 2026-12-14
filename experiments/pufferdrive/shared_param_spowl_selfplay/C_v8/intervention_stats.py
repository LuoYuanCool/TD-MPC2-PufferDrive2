"""CPU-only paired inference for native T4–6 branches. No model or environment calls."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from C_v7.analysis_cv7 import draws_for
from common_sp import atomic_write_text

DATA = ROOT/'artifacts/interventions'
OUT = ROOT/'analysis/interventions'
SPEC = json.loads((ROOT/'configs/interventions.json').read_text())
MODELS = SPEC['t6_models']
METHODS = ('G1','G2','G3','segment')
KEY = ['scenario_id','track_id']
SOURCES = ('start','D275','D300','middle','all')


def write(name, rows):
    frame = rows if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows)
    path = OUT/(name+'.csv')
    tmp = path.with_suffix('.partial')
    frame.to_csv(tmp,index=False,float_format='%.10g')
    tmp.replace(path)
    return frame


def read(name):
    return torch.load(DATA/name,map_location='cpu',weights_only=False)


def historical(step):
    path = ROOT.parent/f'C_v7/D/evaluations/{step}000/default_actor_all_vehicles.csv'
    return pd.read_csv(path,dtype={'scenario_id':str}).set_index(KEY,verify_integrity=True)


class Cluster:
    """Each draw contains whole scenes. Compute ratios of drawn sums, including matching denoms."""
    def __init__(self):
        self.snap = pd.read_csv(OUT/'snapshots.csv',dtype={'scenario_id':str}).set_index('snapshot')
        self.ids,self.draws = draws_for(historical(275))
        index = self.ids.get_indexer(self.snap.scenario_id)
        self.active,self.code = np.unique(index,return_inverse=True)
        if self.active.min() < 0:
            raise ValueError('Unknown scenario_id')
        self.draws = self.draws[:,self.active]
        self.scope = {k: (self.snap.source==k).to_numpy() for k in SOURCES[:3]}
        self.scope.update(middle=self.snap.tick.to_numpy()>0,all=np.ones(len(self.snap),bool))

    def dist(self,ids,metrics):
        # metrics are per-snapshot values or (numerator, denominator) pairs.
        codes = self.code[ids]
        one = np.ones(len(ids))
        vals = []
        for x in metrics.values():
            if isinstance(x,tuple):
                a,b = x
            else:
                a,b = np.where(np.isfinite(x),x,0.),np.isfinite(x)
            vals.extend([a*one,b*one])
        raw = np.array(vals).T
        sums = np.zeros((self.draws.shape[1],raw.shape[1]))
        np.add.at(sums,codes,raw)
        sample = self.draws@sums
        with np.errstate(divide='ignore',invalid='ignore'):
            return sample[:,::2]/sample[:,1::2]

    def base(self,ids):
        q = self.snap.loc[ids]
        return dict(n=len(q),vehicles=len(q.drop_duplicates(KEY)),scenes=q.scenario_id.nunique())

    def estimate(self,ids,metrics):
        return {**self.base(ids),**interval(self.dist(ids,metrics),metrics)}


def interval(dist,metrics):
    out = {}
    for k,x in zip(metrics,dist.T):
        finite = x[1:][np.isfinite(x[1:])]
        if not len(finite):
            continue
        lo,hi = np.quantile(finite,[.025,.975])
        out[k] = x[0]
        out[k+'_lo'] = lo
        out[k+'_hi'] = hi
        if len(finite)!=20000:
            out[k+'_valid_draws'] = len(finite)
    return out


def crossed(cl):
    rows = pd.read_csv(OUT/'cross.csv',dtype={'scenario_id':str})
    fields = 'safe success incident collision offroad timeout speed advance end_distance steps score cost'.split()
    ids = np.flatnonzero(cl.scope['start'])
    results = []
    for fixed,subset in rows.groupby('fixed_first'):
        runs = {}
        for (car,bg),x in subset.groupby(['ego','bg']):
            x = x.set_index('snapshot').loc[ids]
            if not x[KEY].equals(cl.snap.loc[ids,KEY]):
                raise ValueError('Unmatched target vehicle')
            metrics = {k:x[k].to_numpy(float) for k in fields}
            runs[car,bg] = cl.dist(ids,metrics)
            row = dict(fixed_first=fixed,ego=car,bg=bg,name=f'{car}/{bg}',safe_n=x.safe.sum(),
                       **cl.base(ids),**interval(runs[car,bg],metrics))
            if car==bg and not fixed:
                ref = historical(car[1:]).loc[pd.MultiIndex.from_frame(x[KEY])]
                row['historical_safe'] = ref.safe_success.sum()
                row['safe_mismatches'] = (ref.safe_success.to_numpy()!=x.safe.to_numpy()).sum()
                row['length_mismatches'] = (ref.episode_length.to_numpy()!=x.steps.to_numpy()).sum()
            results.append(row)
        a,b,c,d = [runs[key] for key in [('D275','D275'),('D300','D275'),('D275','D300'),('D300','D300')]]
        for key,z in {'ego':(b-a+d-c)/2, 'others':(c-a+d-b)/2, 'interaction':d-c-b+a, 'both':d-a,
                      'ego_old_bg':b-a,'ego_new_bg':d-c,'others_old_ego':c-a,'others_new_ego':d-b}.items():
            results.append(dict(fixed_first=fixed,name=key,**cl.base(ids),**interval(z,fields)))
    return write('cross_summary',results)


def cosine(a,b):
    dot = (a*b).sum(-1)
    scale = np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1)
    return np.divide(dot,scale,out=np.full_like(dot,np.nan,dtype=float),where=scale>0).clip(-1,1)


def scopes(ids,cl):
    for name,mask in cl.scope.items():
        select = mask[ids]
        if select.any():
            yield name,select


def summarize(cl,ids,data,metrics,contrasts):
    # Array shape is [n_snapshots, fields] per model, with optional denominator columns.
    rows = []
    for scope,mask in scopes(ids,cl):
        matched = ids[mask]
        common = dict(scope=scope,**cl.base(matched))
        def distributions(model):
            terms = {k:(data[model][k][mask],data[model][d][mask]) if d else data[model][k][mask]
                     for k,d in metrics.items()}
            return cl.dist(matched,terms)
        dist = {k:distributions(k) for k in data}
        for k,values in dist.items():
            rows.append(dict(**common,model=k,**interval(values,metrics)))
        for x,y in contrasts:
            if x in dist and y in dist:
                rows.append(dict(**common,model=f'{x} - {y}',**interval(dist[x]-dist[y],metrics)))
        if 'B300/H3' in dist:
            for x,y in [('B300','R300'),('C300','D300')]:
                change = (dist[x+'/H3']-dist[x+'/H0'])-(dist[y+'/H3']-dist[y+'/H0'])
                rows.append(dict(**common,model=f'({x} - {y}) H3-H0',**interval(change,metrics)))
    return rows


def score_stats(valid,truth,pred,actor,ref,grad=None,actual_grad=None):
    """Match only actions from the same snapshot. Exclude ties in truth, count prediction ties as half."""
    ii,jj = np.triu_indices(pred.shape[1],1)
    pairs = valid[:,ii]&valid[:,jj]
    sign = np.sign(truth[:,ii]-truth[:,jj])
    select = pairs & (sign!=0)
    chosen = (pred==np.where(valid,pred,-np.inf).max(1,keepdims=True))&valid
    chosen_truth = (truth*chosen).sum(-1)/chosen.sum(-1)
    out = dict(actions=valid.sum(-1), pairs=pairs.sum(-1), distinct=select.sum(-1),
               concordance=(((np.sign(pred[:,ii]-pred[:,jj])*sign+1)*.5)*select).sum(-1),
               top=chosen_truth,gain=chosen_truth-truth[:,actor],gain_ref=chosen_truth-truth[:,ref],
               regret=np.where(valid,truth,-np.inf).max(-1)-chosen_truth,all_tied=~select.any(1),
               mae=(np.abs(pred-truth)*valid).sum(-1),bias=((pred-truth)*valid).sum(-1))
    out['distinguishable'] = out['distinct']
    if grad is not None:
        cos = cosine(grad,actual_grad)
        nonzero = np.isfinite(cos)&valid
        out.update(angular_samples=nonzero.sum(1),grad_cos=np.where(nonzero,cos,0.).sum(1),
                   grad_aligned=((cos>0)&nonzero).sum(1))
    return out


RANK = {'concordance':'distinct','distinguishable':'pairs','all_tied':None,'mae':'actions',
        'bias':'actions','top':None,'gain':None,'gain_ref':None,'regret':None}
WM = {**RANK,'grad_cos':'angular_samples','grad_aligned':'angular_samples',
      'brier':'actions','cost_mae':'actions','cost_bias':'actions',
      'native_mae':None,'native_brier':None,'native_cost_mae':None,'native_grad_cos':None}


def all_branches():
    batches = []
    for path in sorted(DATA.glob('scores_*.pt'),key=lambda p:int(p.stem.split('_')[1])):
        item = read(path.name)
        batches.append(item)
    return batches


def ranking(cl,batches,eligibility):
    """Sorted by common native snapshot and first action. All tails scored on the exact same pool."""
    ids = np.concatenate([x['snapshots'] for x in batches])
    if not np.array_equal(ids,cl.snap.index):
        raise ValueError('Partial scoring queue')
    arms = batches[0]['arm']
    idx = arms.index
    count = len(arms)
    actions = np.concatenate([x['actions'][:,:count] for x in batches])
    real = {k:np.concatenate([x['real'][k] for x in batches]) for k in batches[0]['real']}
    valid = ~(np.tril((actions[:,:,None,:]==actions[:,None,:,:]).all(-1),k=-1).any(-1))
    pool = dict(snapshot=ids.repeat(count),arm=np.tile(arms,len(ids)),unique=valid.ravel(),
                longitudinal=actions[...,0].ravel(),steering=actions[...,1].ravel())
    for key,value in real.items():
        pool[key]=value.ravel()
    costs,tail_values,world = {},{},{}
    for name in SPEC['anchors']:
        pred = np.concatenate([x['pred'][name][:,0,:count] for x in batches]).astype(float)
        for j,k in enumerate(('task','p','cost_head','q1','q2','grad_a','grad_s')):
            pool[name+'_'+k] = pred[:,:,j].ravel()
        for j,label in enumerate(('head','q1','q2'),2):
            target = real['first_cost' if j==2 else 'cost']
            item = score_stats(valid,-target,-pred[:,:,j],idx(name),idx('D275'))
            for k in ('bias','top'):
                item[k] = -item[k]  # report native cost and predicted minus true bias
            item['mse'] = (((pred[:,:,j]-target)**2)*valid).sum(-1)
            costs[f'{name}/{label}'] = item
        if name in MODELS:
            tail = np.concatenate([x['tails'][name] for x in batches])
            for j,g in enumerate(METHODS[:3]):
                pool[name+'_'+g+'_tail'] = tail[:,j].ravel()
                tail_values[f'{name}/{g}'] = score_stats(valid,real['score'],tail[:,j],idx(name),idx('D275'))
    frame = pd.DataFrame(pool)
    frame.to_csv(DATA/'candidate_scores.csv.gz',index=False,float_format='%.10g')
    cost_metrics = {**RANK,'mse':'actions'}
    cost_pairs = [(f'{group}/q2',f'{group}/q1') for group in SPEC['anchors']]
    cost_pairs += [(f'{x}/q1',f'{y}/q1') for x,y in [('C300','D300'),('D300','D275'),('B300','R300')]]
    cost_stats = pd.DataFrame(summarize(cl,ids,costs,cost_metrics,cost_pairs))
    for k in ('','_lo','_hi'):
        cost_stats['rmse'+k] = cost_stats['mse'+k].where(~cost_stats.model.str.contains(' - ')).pow(.5)
    write('cost_ranking',cost_stats)
    combos = [(f'{model}/{g}',f'{model}/G1') for model in MODELS for g in ('G2','G3')]
    combos += [('C300/'+g,'D300/'+g) for g in METHODS[:3]]
    mask = eligibility['G3']
    tail = summarize(cl,ids[mask],{a:{k:v[mask] for k,v in b.items()} for a,b in tail_values.items()},RANK,combos)
    tail_stats = write('tail_ranking',tail)

    mid = [x for x in batches if x['own'] is not None]
    ids_mid = np.concatenate([x['snapshots'] for x in mid])
    actual = {k:np.concatenate([x['own'][k] for x in mid]) for k in mid[0]['own']}
    sub = valid[ids_mid]
    names = ('D275','D300','R300','B300','C300')
    for name in names:
        pred = np.concatenate([x['pred'][name] for x in mid]).astype(float)
        for h in range(4):
            p = pred[:,h]
            item = score_stats(sub,real['score'][ids_mid],p[:,:count,0],idx(name),idx('D275'),
                               p[:,:count,5:],pred[:,0,:count,5:])
            q = p[:,:count,3]-real['cost'][ids_mid]
            item.update(brier=(((p[:,:count,1]-real['safe'][ids_mid])**2)*sub).sum(1),
                        cost_mae=(abs(q)*sub).sum(1),cost_bias=(q*sub).sum(1),
                        native_mae=abs(p[:,-1,0]-actual['score']),
                        native_brier=(p[:,-1,1]-actual['safe'])**2,
                        native_cost_mae=abs(p[:,-1,3]-actual['cost']),
                        native_grad_cos=cosine(p[:,-1,5:],pred[:,0,-1,5:]))
            world[f'{name}/H{h}'] = item
    pairs = [(f'{name}/H{h}',f'{name}/H0') for h in range(1,4) for name in names]
    pairs += [(f'{x}/H{h}',f'{y}/H{h}') for h in range(4)
              for x,y in [('B300','R300'),('C300','D300'),('D300','D275')]]
    world_stats = write('world_model',summarize(cl,ids_mid,world,WM,pairs))
    return world_stats,tail_stats,cost_stats


def aggregate_probes(stage):
    files = sorted(DATA.glob(stage+'_*.pt'),key=lambda x:int(x.stem.split('_')[1]))
    probes = [read(path.name)['probes'] for path in files]
    data = {}
    for m in METHODS:
        data[m] = {k:np.concatenate([q[m][k] for q in probes]) for k in probes[0][m] if k!='outcomes'}
        data[m].update({k:np.concatenate([q[m]['outcomes'][k] for q in probes]).astype(float)
                        for k in probes[0][m]['outcomes']})
    return data


def supportive(q):
    pos,neg = (q['delta'][:,i]>0 for i in (1,2))
    return dict(both=(pos&neg).all(1),plus=(pos&~neg).all(1),minus=(neg&~pos).all(1),
                mixed=(pos|neg).all(1)&~pos.all(1)&~neg.all(1),
                zero=~(pos|neg).all(1),pos_all=pos.all(1),neg_all=neg.all(1))


def arm_metrics(q,left,right):
    # A random arm averages repeats inside a snapshot; resampling never breaks those pairs.
    def change(v):
        return (v[:,left]-v[:,right]).mean(1)
    metrics = {k:change(q[k]) for k in ('score','safe','collision','offroad','timeout','cost')}
    metrics['predicted'] = change(q['pred']).mean(1)
    metrics['immediate_task'] = change(q['instant_task']).mean(1)
    metrics['rescued'] = (q['safe'][:,left]>q['safe'][:,right]).mean(1)
    metrics['lost'] = (q['safe'][:,left]<q['safe'][:,right]).mean(1)
    metrics['improved'] = (q['score'][:,left]>q['score'][:,right]).mean(1)
    metrics['changed'] = (q['score'][:,left]!=q['score'][:,right]).mean(1)
    metrics['direction_valid'] = metrics['improved']
    return metrics


def quality(q,ref):
    cos = cosine(q['grad'][:,0],ref['grad'][:,0])
    return dict(grad_norm=np.linalg.norm(q['grad'],axis=-1).mean(1),
                cos_to_local=cos,grad_aligned=np.where(np.isfinite(cos),cos>0,np.nan),
                safe=q['safe'][:,0],score=q['score'][:,0],
                collision=q['collision'][:,0],offroad=q['offroad'][:,0],timeout=q['timeout'][:,0],
                before_3=q['decisive'][:,0]<=3,
                **supportive(q))


def comparisons(q,common):
    support = supportive(q)
    random = np.arange(3,3+SPEC['random_repeats'])
    for sign,other,label in ((1,2,'pos'),(2,1,'neg')):
        ok = support[label+'_all']
        for bucket,accept in (('available',ok),('both',support['both']),('one',ok&~support['both'])):
            accept = common & accept
            if not accept.any():
                continue
            for ctrl,which in (('base',[0]),('random',random)):
                yield bucket,label,ctrl,accept,[sign],which
            if bucket=='both' and sign==1:
                yield bucket,label,'neg',accept,[sign],[other]
    yield 'all','random','base',common,random,[0]


def paired_gradients(cl,allq):
    # Compare return changes at the same snapshots under each policy's own feasible perturbation.
    models = list(allq)
    meta = cl.snap.reset_index()
    coverage,short,paired,raw = [],[],[],[]
    gate = {m:np.logical_and.reduce([x[m]['decisive'][:,0]>3 for x in allq.values()]) for m in METHODS}
    for m in METHODS:
        eligible = gate[m]
        for name in models:
            q = allq[name][m]
            info = quality(q,allq[name]['G1'])
            state = meta[['scenario_id','track_id','source','snapshot']].copy()
            state['model'] = name
            state['method'] = m
            state['eligible'] = eligible
            for key,v in info.items():
                state[key] = v
            for j,label in enumerate(('base','plus','minus','random0','random1')):
                for item in ('score','safe','collision','offroad','timeout','steps','cost'):
                    state[f'{label}_{item}'] = q[item][:,j]
                state[f'{label}_radius'] = q['delta'][:,j].mean(1)
                state[f'{label}_pred'] = q['pred'][:,j].mean(1)
            raw.append(state)
            for scope,subset in cl.scope.items():
                ok = subset & eligible
                ids = np.flatnonzero(ok)
                stats = cl.estimate(ids,{k:v[ok] for k,v in info.items()})
                a,b = q['delta'][ok,1,:],q['delta'][ok,2,:]
                norms = np.maximum(a,b).ravel()
                row = dict(scope=scope,method=m,model=name,**stats,total=int(subset.sum()),
                           accepted=int(ok.sum()),coverage=float(ok.sum()/subset.sum()),
                           steps=len(norms),two_steps=int(((a>0)&(b>0)).sum()),
                           one_steps=int(((a>0)^(b>0)).sum()),zero_steps=int((norms==0).sum()),
                           mean_radius=float(norms.mean()),median_radius=float(np.median(norms)),
                           full_radius=float(np.mean(norms>=SPEC['step_l2']-1e-7)),
                           safe_n=int(q['safe'][ok,0].sum()),failed_n=int((1-q['safe'][ok,0]).sum()))
                coverage.append(row)
            for bucket,action,ctrl,take,left,right in comparisons(q,eligible):
                changes = arm_metrics(q,left,right)
                if action!='random':
                    changes['radius'] = q['delta'][:,left].mean((1,2))
                for scope,sel in cl.scope.items():
                    ids = np.flatnonzero(take & sel)
                    if not len(ids):
                        continue
                    data = {k:v[ids] for k,v in changes.items()}
                    wins = data['improved']
                    non_ties = data['changed']
                    data['direction_valid'] = (wins,non_ties)
                    result = cl.estimate(ids,data)
                    short.append(dict(scope=scope,method=m,model=name,boundary=bucket,
                                      intervention=action,control=ctrl,**result,
                                      rescued_n=result['rescued']*len(ids),lost_n=result['lost']*len(ids),
                                      net_n=result['safe']*len(ids),non_ties=non_ties.sum()))
        # Joint support is mandatory for cross-model differences and for cross-horizon differences.
        for pair_type in ('vs_D','vs_local'):
            for name in models:
                if pair_type=='vs_D':
                    if name=='D300':
                        continue
                    ref = allq['D300'][m]
                    compare = f'{name}/{m} - D300/{m}'
                else:
                    if m not in ('G2','G3'):
                        continue
                    ref = allq[name]['G1']
                    compare = f'{name}/{m} - {name}/G1'
                a = allq[name][m]
                for sign,label in ((1,'pos'),(2,'neg')):
                    key = label+'_all'
                    common = eligible & supportive(a)[key] & supportive(ref)[key]
                    for scope,subset in cl.scope.items():
                        ids = np.flatnonzero(subset & common)
                        if not len(ids):
                            continue
                        first = arm_metrics(a,[sign],[0])
                        second = arm_metrics(ref,[sign],[0])
                        changes = {k:first[k][ids]-second[k][ids] for k in ('score','safe','collision','offroad','cost','improved','changed')}
                        paired.append(dict(scope=scope,model=compare,intervention=label,**cl.estimate(ids,changes)))
    if len(models)>1:
        write('gradient_pairs',paired)
        pd.concat(raw,ignore_index=True).to_csv(DATA/'gradient_states.csv.gz',index=False,float_format='%.10g')
    return gate,write('coverage',coverage),write('gradient_effects',short)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--d0-only',action='store_true')
    args = parser.parse_args()
    cl = Cluster()
    cross = crossed(cl)
    results = {'D300':aggregate_probes('d0')}
    if not args.d0_only:
        results['C300'] = aggregate_probes('c')
    gate,coverage,effects = paired_gradients(cl,results)
    if not args.d0_only:
        world,tails,cost = ranking(cl,all_branches(),gate)
        from intervention_report import publish
        publish(cross,world,tails,cost,coverage,effects)
