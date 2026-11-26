"""Target-only on-policy rollouts, native timeout bootstrap, and recurrent PPO."""
import numpy as np
import torch
from torch.nn.utils.rnn import PackedSequence
from protocol_native import (BATCH, CLIP, DEVICE, ENTROPY, EPOCHS, GAMMA, HORIZON, LAMBDA,
                             MINIBATCHES, PREVIOUS, START_LR, STEPS, VALUE_COEF,
                             continuous_ppo, infer, zeros)

class Rollout:
    def __init__(self, env, model):
        self.env=env
        self.h,self.c=zeros(env.size,model)
        self.enabled=np.ones(env.size,dtype=bool)

    @torch.no_grad()
    def collect(self, model):
        env=self.env;n=env.size
        h0,c0=self.h,self.c
        obs=torch.empty((HORIZON,n,env.width),device=DEVICE)
        controls=torch.empty((HORIZON,n,2),device=DEVICE)
        values=torch.empty((HORIZON,n),device=DEVICE)
        logp=torch.empty_like(values)
        rewards=np.empty((HORIZON,n),np.float32)
        terms=np.empty_like(rewards,dtype=bool);truncs=np.empty_like(terms)
        timeout_obs=[];timeout_h=[];timeout_c=[]
        for t in range(HORIZON):
            obs[t].copy_(torch.from_numpy(env.obs))
            dist,value,h,c=infer(model,obs[t],self.h,self.c)
            u=continuous_ppo.draw(dist.mean,dist.log_std)
            controls[t]=u;values[t]=value
            logp[t]=continuous_ppo.log_probability(dist.mean,dist.log_std,u)
            native_next,rewards[t],terms[t],truncs[t]=env.step(u.tanh().cpu().numpy(),self.enabled)
            timed_out=np.flatnonzero(truncs[t] & ~terms[t])
            if len(timed_out):
                ix=torch.as_tensor(timed_out,device=DEVICE)
                timeout_obs.append(native_next[timed_out].copy())
                timeout_h.append(h.index_select(0,ix));timeout_c.append(c.index_select(0,ix))
            keep=torch.as_tensor(~(terms[t]|truncs[t]),device=DEVICE)[:,None]
            self.h,self.c=h*keep,c*keep
        _,tail,_,_=infer(model,torch.as_tensor(env.obs,device=DEVICE),self.h,self.c)
        following=torch.cat((values[1:],tail.unsqueeze(0)))
        if timeout_obs:
            _,tv,_,_=infer(model,torch.as_tensor(np.concatenate(timeout_obs),device=DEVICE),
                           torch.cat(timeout_h),torch.cat(timeout_c))
            following[torch.as_tensor(truncs & ~terms,device=DEVICE)]=tv
        ends=terms|truncs
        delta=torch.as_tensor(rewards,device=DEVICE)+GAMMA*following.masked_fill(torch.as_tensor(terms,device=DEVICE),0)-values
        carry=GAMMA*LAMBDA*torch.as_tensor(~ends,device=DEVICE)
        advantage=torch.empty_like(delta)
        last=torch.zeros_like(tail)
        for t in reversed(range(HORIZON)):
            last=delta[t]+carry[t]*last;advantage[t]=last
        returns=values+advantage
        advantage=(advantage-advantage.mean())/(advantage.std(unbiased=False)+1e-8)
        return dict(obs=obs,u=controls,logp=logp,value=values,adv=advantage,returns=returns,
                    h=h0,c=c0,ends=ends,reward_mean=float(rewards.mean()),
                    executed_std=controls.tanh().std(dim=(0,1),unbiased=False).cpu().tolist())

def recurrent_outputs(model, observations, h0, c0, ends):
    """Evaluate all real rows by packing contiguous lives, then restore rollout order."""
    t_count,n=ends.shape
    segments=[]
    for slot in range(n):
        start=0
        for finish in np.flatnonzero(ends[:-1,slot])+1:
            segments.append((start,finish,slot));start=finish
        segments.append((start,t_count,slot))
    segments.sort(key=lambda s:s[1]-s[0],reverse=True)
    starts,stops,slots=np.asarray(segments).T
    lengths=stops-starts
    t=np.arange(lengths[0])[:,None]
    active=t<lengths
    order=((starts+t)*n+slots)[active]
    def index(x):return torch.as_tensor(x,device=DEVICE)
    embedding=model.policy.encode_observations(observations.reshape(t_count*n,-1))
    packed=PackedSequence(embedding.index_select(0,index(order)),torch.from_numpy(active.sum(axis=1)))
    # Rollout-start segments use their actual incoming recurrent state. All later
    # segments start immediately after a native terminal/truncation and begin at zero.
    incoming=index(starts==0)[:,None]
    lane=index(slots)
    state=((h0.index_select(0,lane)*incoming)[None],(c0.index_select(0,lane)*incoming)[None])
    encoded,_=model.lstm(packed,state)
    output=encoded.data.index_select(0,index(np.argsort(order)))
    dist,value=model.policy.decode_actions(output)
    return dist,value.flatten()

def update(model, optimizer, batch, step_before):
    totals=torch.zeros(6,device=DEVICE)
    num_updates=EPOCHS*MINIBATCHES
    for epoch in range(EPOCHS):
        permutation=np.random.permutation(batch["ends"].shape[1])
        for number,lanes in enumerate(np.array_split(permutation,MINIBATCHES)):
            j=epoch*MINIBATCHES+number
            # Exact endpoints include 3e-4 on the first update and 0 on the last.
            position=step_before+BATCH*j/(num_updates-1)
            lr=START_LR*(1-position/STEPS)
            for group in optimizer.param_groups:group["lr"]=lr
            ix=torch.as_tensor(lanes,device=DEVICE)
            dist,value=recurrent_outputs(model,batch["obs"][:,ix],batch["h"][ix],batch["c"][ix],batch["ends"][:,lanes])
            u=batch["u"][:,ix].reshape(-1,2)
            log_ratio=continuous_ppo.log_probability(dist.mean,dist.log_std,u)-batch["logp"][:,ix].reshape(-1)
            ratio=log_ratio.exp()
            advantage=batch["adv"][:,ix].reshape(-1)
            clipped=ratio.clamp(1-CLIP,1+CLIP)
            policy_loss=-torch.minimum(ratio*advantage,clipped*advantage).mean()
            old=batch["value"][:,ix].reshape(-1)
            target=batch["returns"][:,ix].reshape(-1)
            vc=old+(value-old).clamp(-PREVIOUS["value_clip"],PREVIOUS["value_clip"])
            value_loss=.5*torch.maximum((value-target).square(),(vc-target).square()).mean()
            entropy=-continuous_ppo.log_probability(dist.mean,dist.log_std,continuous_ppo.draw(dist.mean,dist.log_std)).mean()
            loss=policy_loss+VALUE_COEF*value_loss-ENTROPY*entropy
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad=torch.nn.utils.clip_grad_norm_(model.parameters(),PREVIOUS["max_grad_norm"],error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                kl=(torch.expm1(log_ratio)-log_ratio).mean()
                totals+=len(old)*torch.stack((policy_loss,value_loss,entropy,kl,(ratio!=clipped).float().mean(),grad))
    result=dict(zip(("policy_loss","value_loss","entropy","approx_kl","clip_fraction","grad_norm"),
                    (totals/(EPOCHS*BATCH)).tolist()))
    action_std=model.policy.log_std.detach().clamp(model.policy.min_log_std,model.policy.max_log_std).exp().cpu().tolist()
    return dict(**result,lr=lr,action_std_long=action_std[0],action_std_steer=action_std[1],
                executed_std_long=batch["executed_std"][0],executed_std_steer=batch["executed_std"][1])

