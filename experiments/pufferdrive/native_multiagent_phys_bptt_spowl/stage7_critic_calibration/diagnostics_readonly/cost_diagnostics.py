"""Read-only Actor/Critic scoring of Stage 7 cached latents. No simulator or learner imports."""
import csv
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import torch
from local_statistics import pearson, ranks
from torch.nn import functional as F

OUT = Path(__file__).resolve().parent
STAGE = OUT.parent
sys.path.insert(0, str(STAGE.parents[3] / 'tdmpc2'))
from common.math import two_hot, two_hot_inv

SOURCES = ('det','random','P0','P1')
PARTS = ('cal_train','cal_val','cal_audit')
GAMMA = np.array([.95,.997])
CONFIG = SimpleNamespace(num_bins=101,vmin=-10,vmax=10,bin_size=.2)
PRE = STAGE.parent.parent/'native_multiagent_spowl_ddr_v1_struct_enc_10m/checkpoints/resume.pt'
POST = STAGE/'checkpoints/spowl_10m_critic_cal_stage7.pt'
GROUPS = {'Q':('_Qs.params.','_target_Qs_params.'), 'C':('cost_values.params.','target_cost_values.params.')}


def dump(name,data):
    (OUT/name).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def networks(state,scope,device):
    return {k.removeprefix(scope):v.to(device) for k,v in state.items() if k.startswith(scope) and torch.is_tensor(v)}


def mlp(x,p,heads):
    for layer in range(3):
        name = f'{layer}.'
        weight,bias = p[name+'weight'],p[name+'bias']
        if heads:
            x = torch.matmul(x,weight.transpose(-1,-2))+bias[:,None,:]
        else:
            x = F.linear(x,weight,bias)
        if layer<2:
            scale,shift = p[name+'ln.weight'],p[name+'ln.bias']
            if heads:
                x = F.layer_norm(x,(x.shape[-1],))*scale[:,None,:]+shift[:,None,:]
            else:
                x = F.layer_norm(x,(x.shape[-1],),scale,shift)
            x = F.mish(x)
    return x


def target(z,nets):
    action = mlp(z,nets['_pi.'],False)[:,:2].tanh()
    features = torch.cat((z,action),1)[None]
    q = two_hot_inv(mlp(features,nets[GROUPS['Q'][1]],True),CONFIG).squeeze(-1)
    c = two_hot_inv(mlp(features,nets[GROUPS['C'][1]],True),CONFIG).squeeze(-1)
    return torch.stack(((q.sort(0).values * q.new_tensor([.4,.3,.2,.1,0])[:,None]).sum(0),c.mean(0)),1)


def table_block(path):
    with np.load(path) as f:
        z,a,rc,term,trunc,length,prefix,first,scene = [f[k] for k in (
            'z','action','signal','terminated','truncated','length','prefix','prefix_start','scenario_id')]
    source = path.name.split('_')[0]
    h = int(first) if source in ('P0','P1') else 0
    records = []
    for i,n in enumerate(length):
        if n<=h:
            continue
        start = np.arange(h,n)
        assert term[i,n-1] or trunc[i,n-1]
        category = np.zeros(len(start),dtype=np.int8)
        if source=='random':
            category.fill(1)
        elif source in ('P0','P1'):
            category[start<h+prefix[i]-1] = 2
            category[start==h+prefix[i]-1] = 3
            category[start>=h+prefix[i]] = 4
        td = np.isin(category,[1,2])
        observed = rc[i,start].copy()
        for t in range(len(start)-2,-1,-1):
            observed[t] += GAMMA*observed[t+1]
        factor = np.where(td[:,None],GAMMA*(~term[i,start,None]),
                          (not term[i,n-1])*GAMMA**(n-start[:,None])).astype(np.float32)
        key = np.where(td,start+1,n)
        records.append(dict(z=z[i,start],a=a[i,start],target_z=z[i,key],factor=factor,
            finite=observed,stage_base=np.where(td[:,None],rc[i,start],observed),event=rc[i,start,1],
            category=category,t=start,timeout=np.full(len(start),not term[i,n-1]),
            scene=np.full(len(start),scene[i]),source=np.full(len(start),source)))
    return {k:np.concatenate([r[k] for r in records]) for k in records[0]} if records else None


def distribution(values):
    return dict(n=len(values),zero=float(np.mean(values==0)),nonzero=float(np.mean(values!=0)),
                negative=float(np.mean(values<0)),mean=float(values.mean()),stdev=float(values.std()),
                **{f'p{p}':float(v) for p,v in zip((50,75,90,95,99),np.percentile(values,[50,75,90,95,99]))})


def error(pred,true):
    d = pred-true
    return dict(n=len(d),prediction_mean=float(pred.mean()),prediction_abs_le_0p1=float(np.mean(abs(pred)<=.1)),
        bias=float(d.mean()),mae=float(np.abs(d).mean()),rmse=float(np.sqrt((d*d).mean())))


def conditional(data,mask,key):
    true = data[key][mask,1].astype(float)
    if not len(true):
        return None
    pre,post = [data[v][mask,1].astype(float) for v in ('pre','post')]
    groups = [('all',np.ones(len(true),bool)),('zero',true==0),('nonzero',true!=0),('negative',true<0)]
    positive = true[true>0]
    edges = np.unique(np.quantile(positive,[.25,.5,.75,.9,1])).tolist() if len(positive) else []
    low = 0.
    for high in edges:
        groups.append((f'({low:.7g},{high:.7g}]',(true>low)&(true<=high)))
        low = high
    return dict(distribution=distribution(true),groups={
        name:{v:error(p[idx],true[idx]) for v,p in [('pre',pre),('post',post)]}
        for name,idx in groups if idx.any()})


def summarize(rows):
    groups = {'all':np.ones(len(rows['source']),bool)}
    groups.update({s:rows['source']==s for s in SOURCES})
    groups.update({'MC':~np.isin(rows['category'],[1,2]),'TD':np.isin(rows['category'],[1,2])})
    result = {}
    for name,m in groups.items():
        result[name] = dict(event=distribution(rows['event'][m]),finite=conditional(rows,m,'finite'),
                            stage_base=conditional(rows,m,'stage_base'),fixed=conditional(rows,m,'fixed'),
                            moving=conditional(rows,m,'moving'))
        result[name]['cross_entropy'] = {k:rows[k][m].mean(0).tolist() for k in ('pre_fixed_CE','post_fixed_CE','post_moving_CE')}
        result[name]['fixed_post_share_of_CE'] = (rows['post_fixed_CE'][m].sum(0)/rows['post_fixed_CE'].sum(0)).tolist()
    result['counts'] = {str(k):int(np.sum(rows['category']==k)) for k in range(5)}
    det = groups['det']
    result['det_ranks'] = {}
    for v in ('pre','post'):
        for ref in ('finite','fixed','moving'):
            key = v+'_'+ref
            result['det_ranks'][key] = {}
            for tag,on in [('all',det),('natural',det&~rows['timeout']),('timeout',det&rows['timeout'])]:
                a,b = rows[v][on,1],rows[ref][on,1]
                result['det_ranks'][key][tag] = [pearson(a,b),pearson(ranks(a),ranks(b))]
    result['fixed_to_moving_target'] = {}
    for tag,m in groups.items():
        on = m&(rows['timeout'] | groups['TD'])
        diff = rows['moving'][on]-rows['fixed'][on]
        result['fixed_to_moving_target'][tag] = dict(n=len(diff),mean=diff.mean(0).tolist(),
                                                     mean_abs=np.abs(diff).mean(0).tolist())
    return result


def gap(checkpoint):
    values = {}
    for k,(source,target_scope) in GROUPS.items():
        orig = networks(checkpoint,source,'cpu')
        target_net = networks(checkpoint,target_scope,'cpu')
        keys = sorted(orig)
        assert keys==sorted(target_net)
        a = torch.cat([orig[x].flatten() for x in keys]).double()
        b = torch.cat([target_net[x].flatten() for x in keys]).double()
        d = a-b
        values[k] = dict(l2=d.norm().item(),relative_l2=(d.norm()/a.norm()).item(),
                         rms=d.square().mean().sqrt().item(),max_abs=d.abs().max().item(),n=d.numel())
    return values


@torch.inference_mode()
def main():
    import os
    torch.set_num_threads(8)
    device = torch.device(os.environ.get('DIAG_DEVICE','cpu'))
    pre = torch.load(PRE,mmap=True,map_location='cpu',weights_only=False)
    post = torch.load(POST,mmap=True,map_location='cpu',weights_only=True)
    dump('target_parameter_gaps.json',{'initial_10m':gap(pre['model']),'epoch_2':gap(post['model']),
         'other_epochs':'数据缺失','original_tau':pre['configuration'].get('tau'),
         'epoch':post['epoch'],'updates':post['critic_updates']})
    nets = {kind:{key:networks(model['model'],key,device)
             for key in ('_pi.',*(k for pair in GROUPS.values() for k in pair))}
            for kind,model in [('pre',pre),('post',post)]}
    all_stats = {}
    for part in PARTS:
        batches = []
        for i,path in enumerate(sorted((STAGE/'data'/part).glob('*.npz'))):
            data = table_block(path)
            if data is None:
                continue
            z,a,tz,factor,base = [torch.as_tensor(data.pop(k),device=device) for k in ('z','a','target_z','factor','stage_base')]
            features = torch.cat((z,a),1)[None]
            fixed = base+factor*target(tz,nets['pre'])
            moving = base+factor*target(tz,nets['post'])
            data.update(fixed=fixed.cpu().numpy(),moving=moving.cpu().numpy(),stage_base=base.cpu().numpy())
            for version in ('pre','post'):
                pred,loss_fixed,loss_moving = [],[],[]
                for col,key in enumerate(GROUPS):
                    logits = mlp(features,nets[version][GROUPS[key][0]],True)
                    pred.append(two_hot_inv(logits,CONFIG).mean(0))
                    lp = F.log_softmax(logits,dim=-1)
                    loss_fixed.append(-(lp*two_hot(fixed[:,col:col+1],CONFIG)).sum(-1).mean(0))
                    loss_moving.append(-(lp*two_hot(moving[:,col:col+1],CONFIG)).sum(-1).mean(0))
                data[version] = torch.cat(pred,1).cpu().numpy()
                data[version+'_fixed_CE'] = torch.stack(loss_fixed,1).cpu().numpy()
                data[version+'_moving_CE'] = torch.stack(loss_moving,1).cpu().numpy()
            batches.append(data)
            if (i+1)%100==0:
                print(part,i+1,flush=True)
        rows = {k:np.concatenate([b[k] for b in batches]) for k in batches[0]}
        all_stats[part] = summarize(rows)
        if part=='cal_audit':
            # Validate row identities and scores against the original GPU audit.
            with (STAGE/'results/cal_audit_scores.csv').open() as f:
                records = list(csv.DictReader(f))
            assert len(records)==len(rows['source'])
            assert all((a['scenario_id'],a['source'],int(a['t']))==b for a,b in
                       zip(records,zip(rows['scene'],rows['source'],rows['t']),strict=True))
            columns = {'pre':('pre_Q','pre_C'),'post':('post_Q','post_C'),
                       'fixed':('common_Q_label','common_C_label'),'moving':('moving_Q_label','moving_C_label')}
            differences = {}
            for k,cols in columns.items():
                original = np.array([[float(r[c]) for c in cols] for r in records])
                diff = np.abs(rows[k]-original)
                differences[k] = dict(mae=diff.mean(0).tolist(),p99=np.percentile(diff,99,axis=0).tolist(),
                                      max=diff.max(0).tolist())
                assert diff.mean()<.005,(k,differences[k])
            all_stats['cache_reproduction'] = differences
        dump('cost_distributions.json',all_stats)
        print(part,'scored',len(rows['source']),flush=True)


if __name__=='__main__':
    main()
