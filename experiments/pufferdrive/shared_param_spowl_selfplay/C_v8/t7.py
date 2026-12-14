"""Frozen, common-state single-frame gradients for T7. No optimizer or RNG shared with training."""
import argparse
import json
import numpy as np
import pandas as pd
import torch
from torch.nn.functional import cosine_similarity as cos
from evaluate import ROOT, V7, checkpoint_path, load_cv8, cache
from cv8_model import math, task_scores
from common_sp import enforce_strict_fp32, EVAL_SEED

out=ROOT/'analysis'
stages={'D0':[0,50,100,150,200,225,250,275,300],'C':[0,50,100,150,200,225,250,275,300],
        **{k:[225,250,275,300] for k in 'REAB'}}
def read_states():
    with np.load(cache('D0',275000)/'first_life.npz') as x:
        ok=x['clean_before']
        obs=x['obs'][ok]
        d=x['start_goal_distance'][ok]
        g=x['scenario_id'][ok]
        orig=x['action'][ok]
        tick=x['tick'][ok]
    params=json.loads((ROOT.parents[3]/'tdmpc2/envs/ddr_v1.json').read_text())
    radius=json.loads((V7/'D/configs/resolved.json').read_text())['runtime']['native']['goal_radius']
    amp=params['goal_weight']*np.clip((d-radius)/params['goal_ramp_m'],0,1)
    groups=[]
    for scenario in np.unique(g):
        for side in (False,True):
            ix=np.where((g==scenario)&((d>=100)==side))[0]
            if len(ix):
                groups.append((scenario, 'long' if side else 'short_mid',ix))
    return obs,orig,amp,tick,groups

def evaluate(ag,obs,orig,amp,tick,groups):
    ag.model.eval().requires_grad_(False)
    ag.model._pi.requires_grad_(True)
    params=tuple(ag.model._pi.parameters())
    dev=ag.device
    obs, orig, m=[torch.as_tensor(x,device=dev,dtype=torch.float32) for x in (obs,orig,amp[:,None])]
    factor=.5 if ag.mode=='half_clean_drive' else 1.
    records=[]
    cross=[]
    total={}
    counts={}
    previous=None
    for scenario,stratum,ix in groups:
        index=torch.as_tensor(ix,device=dev)
        with torch.no_grad():
            z=ag.model.encode(obs[index],None)
        _,info=ag.model.pi(z,None)
        a=info['mean']
        q=math.two_hot_inv(ag.model.Q(z,a,None,return_type='all'),ag.cfg).mean(0)
        s,p,_=task_scores(ag,z,a)
        u=s/p.clamp_min(1e-12)
        amp=m[index]
        # Exact chain rule in normalized action space and on the same policy parameters.
        terms=(q,amp*s,amp*u.detach()*p,amp*p.detach()*u)
        grads=[]
        action=[]
        for j,t in enumerate(terms):
            da,*dg=torch.autograd.grad(ag.scale(t).sum(),(a,*params),retain_graph=j<3)
            grads.append(torch.cat([x.flatten() for x in dg])/len(ix))
            action.append(da)
        mat=torch.stack(grads)
        act=torch.stack(action)
        total[stratum]=total.get(stratum,0)+mat*len(ix)
        counts[stratum]=counts.get(stratum,0)+len(ix)
        if stratum=='long' and previous is not None and previous[0]==scenario:
            cross.append(dict(scenario_id=scenario,scope='shared',**cross_stats(previous[1],mat,factor)))
        previous=(scenario,mat)
        a=a.detach()
        delta=a-orig[index]
        p=p.detach()
        saturated=(p>.99).flatten()
        low=(p<.01).flatten()
        coord=act.norm(dim=-1)
        da_q,da_s,da_p,da_u=act
        dot=cos(da_q,da_s,dim=-1)
        init=torch.as_tensor(tick[ix]==0,device=dev)
        fields=dict(p=p.mean(),sg=s.detach().mean(),u_time=u.detach().mean(),q_drive=q.detach().mean(),
                    p_initial=p[init].mean(),sg_initial=s.detach()[init].mean(),p_high=saturated.float().mean(),p_low=low.float().mean(),
                    high_n=saturated.sum(),middle_n=(~(saturated|low)).sum(),p_part_high=coord[2,saturated].mean(),
                    p_part_middle=coord[2,~(saturated|low)].mean(),longitudinal=a[:,0].mean(),steering=a[:,1].mean(),
                    act_l2=delta.norm(dim=-1).mean(),delta_accel=delta[:,0].mean(),act_sat=(a[:,0].abs()>.95).float().mean(),
                    task_dot_delta=(da_s*delta).sum(-1).mean(),time_dot_delta=(da_u*delta).sum(-1).mean(),
                    p_dot_delta=(da_p*delta).sum(-1).mean(),time_accel=da_u[:,0].mean(),p_accel=da_p[:,0].mean(),
                    drive_task_cos_a=dot.mean(),drive_task_negative_a=(dot<0).float().mean(),
                    cos_time_p_a=cos(da_p,da_u,dim=-1).mean(),
                    drive_task_cos=cos(mat[0],mat[1],dim=0),p_time_cos=cos(mat[2],mat[3],dim=0),
                    chain_residual=(da_s-da_p-da_u).abs().max(),actor_chain_residual=(mat[1]-mat[2]-mat[3]).norm(),
                    drive_eff=mat[0].norm()*factor)
        for j,k in enumerate(['drive','task','success','time']):
            fields[k+'_norm']=mat[j].norm()
            fields[k+'_action_norm']=coord[j].mean()
        vals=torch.stack(list(fields.values())).cpu().numpy()
        records.append(dict(scenario_id=scenario,scope=stratum,n=len(ix),vehicles=int((tick[ix]==0).sum()),
                            **dict(zip(fields,vals))))
    agg=cross_stats(*[total[t]/counts[t] for t in ('short_mid','long')],factor)
    return records,cross,agg

def cross_stats(lo,hi,f):
    names=['drive','task','success','time','combined']
    x=cos(lo,hi,dim=1)
    y=cos(f*lo[0]+lo[1],f*hi[0]+hi[1],dim=0)
    return dict(zip(names,torch.cat((x,y.view(1))).cpu().tolist()))

def run(group,states):
    for k in stages[group]:
        path=out/f't7/{group}_{k}.csv'
        if path.exists():
            continue
        enforce_strict_fp32(EVAL_SEED,label=f'C_v8/T7/{group}/{k}')
        ag,_,_=load_cv8(checkpoint_path(group,1000*k),group,1000*k)
        data,cross,aggregate=evaluate(ag,*states)
        df=pd.DataFrame(data+cross+[dict(scenario_id='all',scope='global',**aggregate)])
        df.insert(0,'step',1000*k)
        df.insert(0,'group',group)
        df.to_csv(path.with_suffix('.tmp'),index=False)
        path.with_suffix('.tmp').replace(path)
        print('T7',group,k,'max gradient identity residual',df.chain_residual.max(),'mixed scenes',len(cross),flush=True)
        del ag

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--group',choices=(*stages,'all'),default='all')
    args=parser.parse_args()
    (out/'t7').mkdir(exist_ok=True)
    inputs=read_states()
    for group in (stages if args.group=='all' else (args.group,)):
        run(group,inputs)
