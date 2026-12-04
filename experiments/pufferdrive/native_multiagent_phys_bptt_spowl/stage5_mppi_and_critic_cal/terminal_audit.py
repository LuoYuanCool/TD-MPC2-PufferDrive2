"""Cross-score identical native branches at their true and three predicted endpoints."""
from collections import defaultdict
from copy import deepcopy
import numpy as np
import torch
from base import OUT,CFG,load_models,read,save
from planner import install,Transition
from values import head_values,statistics,ranks,corr,quant
from replay4 import history_np
from spowl_agent import DenseBatch
from common import math
from mixed_env import rng_copy

KINDS=('implicit','P0','P1')
def mean(agent,z):
    return agent.model._pi(z)[...,:2].tanh()

def snapshot(env):
    from simulate import capture
    return [capture(env,i) for i in range(env.size)],rng_copy(),deepcopy(env.rng.bit_generator.state)

def restore(env,s):
    from mixed_env import ARRAYS,CAP,native_copy
    slots,libc,local=s
    env.rng.bit_generator.state=deepcopy(local)
    for i,a in enumerate(slots):
        native_copy(env.ptrs[i],a['actor'])
        for k in ARRAYS:getattr(env.envs[i],k)[:]=a['arrays'][k]
        env.ticks[i]=env.envs[i].tick=a['tick']
        env.obs[i]=a['obs']; env.dense.life[i]=a['ddr']
        ind=slice(i*CAP,(i+1)*CAP)
        for dst,key in ((env.h,'h'),(env.c,'c')):dst[ind].copy_(torch.as_tensor(a[key]))
    rng_copy(libc)

@torch.no_grad()
def predict_prefix(agent,net,kind,x,history,mask,prev,actions):
    from graybox import assemble,history_next
    z=agent.model.encode(x,None)
    alive=torch.ones_like(z[:,0],dtype=torch.bool)
    total=torch.zeros(len(x),2,device=x.device)
    if kind=='P1':past,eff,mover=net.initial(x,history,mask,torch.zeros_like(mask))
    for j,a in enumerate(actions.unbind(1)):
        r=math.two_hot_inv(agent.model.reward(z,a,None),agent.cfg)[:,0]
        c=agent.cost_values(z,a,'cost_heads')[:,0]
        total+=torch.where(alive[:,None],torch.stack((r*.95**j,c*.997**j),1),0.)
        if kind=='implicit': z=agent.model.next(z,a,None)
        else:
            if kind=='P0':x=agent.physical.step(x,a)[0]
            else:
                x,v,past,step=net.advance(agent.physical,x,a,past,eff,mover)
                eff=x[:,8:225].unflatten(-1,(31,7))[...,3]>1e-6
                past=torch.where(eff[...,None],past,0.)
            z=agent.model.encode(x,None)
        alive &= agent.model.termination(z,None)[:,0]<=.5
    val=head_values(agent,z,mean(agent,z))
    full=total+alive[:,None]*val*z.new_tensor([.95**3,.997**3])
    return z,val.cpu().numpy(),full.cpu().numpy()

@torch.no_grad()
def branch(agent,env,active,prefix):
    n=env.size; device=agent.device
    full=np.zeros((n,2));tail=np.zeros_like(full);boot=np.zeros_like(full)
    at=np.zeros_like(full);actual_final=np.zeros((n,env.width),np.float32)
    reached_end=np.zeros(n,bool); observed_endpoint=np.zeros(n,bool)
    on=active.copy()
    for j in range(env.max_steps):
        if not on.any():break
        if j<3:action=prefix[:,j]
        else:
            x=torch.as_tensor(env.obs,device=device)
            action=mean(agent,agent.model.encode(x,None)).cpu().numpy()
        post,r,term,trunc=env.step(action,on)
        rr=np.stack((r,np.isin(env.stats['event'],[1,2])),1)
        full[on]+=rr[on]*np.array([.95**j,.997**j])
        if j>=3:tail[on]+=rr[on]*np.array([.95**(j-3),.997**(j-3)])
        if j==2:
            actual_final[on]=post[on]
            observed_endpoint[on]=True
            reached_end=on&~term
            z=agent.model.encode(torch.as_tensor(actual_final,device=device),None)
            at[reached_end]=head_values(agent,z,mean(agent,z)).cpu().numpy()[reached_end]
        timeout=on&trunc&~term
        if timeout.any():
            if np.any(env.stats['captured'][timeout]!=1):raise RuntimeError('reset obs supplied')
            z=agent.model.encode(torch.as_tensor(post[timeout],device=device),None)
            v=head_values(agent,z,mean(agent,z),True).cpu().numpy()
            boot[timeout]=v*np.array([.95**max(0,j+1-3),.997**max(0,j+1-3)])
        on &= ~(term|trunc)
    if on.any():raise RuntimeError('incomplete actor tail')
    return at,tail,boot,full,reached_end,observed_endpoint,actual_final

@torch.no_grad()
def group(agent,net,part,offset,need):
    cfg=agent.cfg
    seed=CFG['seed']+4096+offset;maps=[r['map_id'] for r in part]
    env=DenseBatch(cfg.drive_map_dir,len(part),seed,cfg.drive_workers,map_ids=maps,evaluation=True)
    try:
        active=np.array([lay.initial_distance>=2 for lay in env.layouts])
        for tick in range(5):
            old=env.obs.copy()
            prev=mean(agent,agent.model.encode(torch.as_tensor(old,device=agent.device),None)).cpu().numpy()
            _,_,t,u=env.step(prev,active);active &= ~(t|u)
        active[np.flatnonzero(active)[need:]]=False
        if not active.any():return [],0
        snaps=snapshot(env)
        x=torch.tensor(env.obs,device=agent.device)
        hist,mask=history_np(old,env.obs,prev,active)
        hist,mask,pv=[torch.as_tensor(v,device=x.device) for v in (hist,mask,prev)]
        seen=torch.tensor(active,device=x.device)
        first=torch.ones(len(x),dtype=torch.bool,device=x.device)
        rng=np.random.default_rng(seed);rows=[]
        for src in KINDS:
            install(agent,src,True,3)
            agent.capture=True
            if src!='implicit': agent.context=Transition(agent,net,src,x,hist,mask,pv,seen)
            torch.manual_seed(seed)
            agent._plan_spowl(x,first,x.new_zeros(3,len(x),2),True)
            plans,ids,valid=[v.numpy() for v in agent.candidates]
            picks=[]
            for lane in range(len(x)):
                elite=ids[lane,valid[lane]]
                other=np.setdiff1d(np.arange(512),elite)
                # A lane with a single eligible elite is recorded as such.
                choices=list(elite[:2])+list(rng.choice(other,2,replace=False))
                picks.append([(int(k),'elite' if k in elite else 'nonelite') for k in choices])
            for j in range(4):
                enable=active & np.array([len(p)>j for p in picks])
                if not enable.any():continue
                ix=[p[min(j,len(p)-1)][0] for p in picks]
                acts=plans[:,np.arange(len(x)),ix].transpose(1,0,2).copy()
                restore(env,snaps)
                at,g,b,full,valid_h,observed,actual=branch(agent,env,enable,acts)
                zreal=agent.model.encode(torch.as_tensor(actual,device=x.device),None)
                a_real=mean(agent,zreal)
                branches={}
                for md in KINDS:
                    zhat,v,f=predict_prefix(agent,net,md,x,hist,mask,pv,torch.as_tensor(acts,device=x.device))
                    fixed=head_values(agent,zhat,a_real).cpu().numpy()
                    branches[md]=(v,f,fixed)
                for i in np.flatnonzero(enable):
                    rows.append(dict(scenario_id=part[i]['scenario_id'],target_track_id=env.identity(i)['target_track_id'],tick=5,source=src,candidate_index=ix[i],selection=picks[i][j][1],actions=acts[i].tolist(),observed_endpoint=bool(observed[i]),live_endpoint=bool(valid_h[i]),true_value=at[i].tolist(),observed_tail=g[i].tolist(),bootstrapped_tail=(g[i]+b[i]).tolist(),observed_full=full[i].tolist(),predicted={k:{'endpoint':v[i].tolist(),'full':f[i].tolist(),'fixed_real_action':fixed[i].tolist()} for k,(v,f,fixed) in branches.items()}))
        return rows,int(active.sum())
    finally:env.close()

def summarize(rows):
    groups=defaultdict(list)
    for r in rows:groups[r['scenario_id']].append(r)
    result={}
    for md in KINDS:
        live=[r for r in rows if r['live_endpoint']]
        gt=np.array([r['observed_tail'] for r in live]);real=np.array([r['true_value'] for r in live])
        pred=np.array([r['predicted'][md]['endpoint'] for r in live])
        fixed=np.array([r['predicted'][md]['fixed_real_action'] for r in live])
        boot=np.array([r['bootstrapped_tail'] for r in live])
        component={}
        for j,k in enumerate(('reward','cost')):
            total=pred[:,j]-gt[:,j];crit=real[:,j]-gt[:,j];wm=pred[:,j]-real[:,j]
            assert np.allclose(total,crit+wm)
            component[k]=dict(total_error=statistics(pred[:,j],gt[:,j]),critic_error=statistics(real[:,j],gt[:,j]),model_added_error=statistics(pred[:,j],real[:,j]),same_real_action_input_error=statistics(fixed[:,j],real[:,j]),actor_action_shift=statistics(pred[:,j],fixed[:,j]),vs_bootstrapped=statistics(pred[:,j],boot[:,j]))
        by={}
        for j,k in enumerate(('reward','cost')):
            rank=[];kendall=[];regret=[]
            for scenes in groups.values():
                # Weight each distinct executed prefix once per originating scene.
                unique={np.asarray(v['actions'],dtype='f').tobytes():v for v in scenes}.values()
                p=np.array([v['predicted'][md]['full'][j] for v in unique]);y=np.array([v['observed_full'][j] for v in unique])
                if j:p=-p;y=-y
                c=corr(ranks(p),ranks(y))
                if c is not None:rank.append(c)
                ii,jj=np.triu_indices(len(p),1);a=np.sign(p[ii]-p[jj]);b=np.sign(y[ii]-y[jj])
                den=np.sqrt((a!=0).sum()*(b!=0).sum())
                if den:kendall.append(np.sum(a*b)/den)
                regret.append(float(y.max()-y[p==p.max()].mean()))
            by[k]=dict(informative=len(rank),spearman=float(np.mean(rank)) if rank else None,kendall_b=float(np.mean(kendall)) if kendall else None,top1_regret=float(np.mean(regret)))
        safe=pred[:,1]<=CFG['cost_limit'];observed_safe=gt[:,1]<=CFG['cost_limit']
        severe=((safe.sum()>=20 and (~observed_safe[safe]).mean()>=.2) or (by['cost']['informative']>=12 and by['cost']['spearman']<=0))
        result[md]=dict(decomposition=component,ranking=by,live=len(live),safe_confusion=dict(predicted_safe_observed_unsafe=int((safe&~observed_safe).sum()),predicted_unsafe_observed_safe=int((~safe&observed_safe).sum()),predicted_safe_observed_safe=int((safe&observed_safe).sum()),predicted_unsafe_observed_unsafe=int((~safe&~observed_safe).sum())),severe_ood=bool(severe))
    return dict(scenes=len(groups),prefixes=len(rows),ranking_target='observed full discounted DDR / event cost with deterministic continuation',return_decomposition='signed mean errors are additive; MAEs separately reported',models=result)

def main():
    a,net=load_models(True);torch.set_float32_matmul_precision('high')
    plan=read(OUT/'configs/cal_split.json')['val'];rows=[];n=0
    dest=OUT/'data/terminal_branches';dest.mkdir(exist_ok=True)
    for off in range(0,len(plan),16):
        file=dest/f'{off:03d}.json'
        if file.exists():block=read(file)
        else:
            raw,num=group(a,net,plan[off:off+16],off,48-n);block=dict(rows=raw,scenes=num);save(file,block)
        rows+=block['rows'];n+=block['scenes']
        if n==48:break
    assert n==48
    save(OUT/'results/planner_terminal_audit.json',summarize(rows))

if __name__=='__main__':main()

