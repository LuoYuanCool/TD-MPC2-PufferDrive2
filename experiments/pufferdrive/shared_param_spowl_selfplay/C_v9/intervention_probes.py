"""Common and model-specific first-action forks. Shared latent-free action/outcome pool on the common path."""
import numpy as np
import torch
from time import perf_counter

from interventions import (EVAL_SEED, STORE, BATCH, SPEC, fleet, read, restore, rng_copy,
                           load_model, load_agent, policy_actions, atomic_torch_save)
from C_v9.intervention_joint import fit, joint
from cv9_model import safety_members

GAMMA = SPEC['cost_gamma']
RADIUS = SPEC['radius']
REPEATS = SPEC['random_repeats']
GROUPS = 'ABCD'


def safety_rollout(ag, probe, z, a, h):
    """Condition on one learned successor at each step. Never query a zero-time actor or critic."""
    if h == 0:
        p, _, q = safety_members(ag,z,a)
        return p.mean(0),q.mean(0)
    # The only deterministic stopping information used is the observed clock.
    u, _, ec, et = joint(ag,probe,z,a).split(1,-1)
    e, s = ec+et, u+ec
    more = z[..., -1] > (1.5/90)
    p,q = torch.zeros_like(e),torch.zeros_like(e)
    if more.any().item():
        zn = ag.model.next(z[more],a[more],None)
        an = ag.model.pi(zn,None)[1]['mean']
        p[more], q[more] = safety_rollout(ag,probe,zn,an,h-1)
    return e+u*p, e+GAMMA*s*q


def gradients(ag,probe,z,anchor):
    if z.requires_grad or any(p.requires_grad for p in ag.model.parameters()) or any(p.requires_grad for p in probe.parameters()):
        raise ValueError('Freeze all parameters during intervention scoring')
    if (z[..., -1] <= .5/90).any():
        raise ValueError('No valid action at this clock')
    a=torch.as_tensor(anchor,device=z.device).detach().requires_grad_(True)
    def diff(y,last=False):
        return torch.autograd.grad(y.sum(),a,retain_graph=not last)[0]
    def sync():
        if a.is_cuda:
            torch.cuda.synchronize(a.device)
    grad,values,durations={},{},{}
    for h in (0,1,3):
        sync()
        start=perf_counter()
        if h==0:
            pm,xm,qm=safety_members(ag,z,a)
            p,q=pm.mean(0),qm.mean(0)
        else:
            p,q=safety_rollout(ag,probe,z,a,h)
        grad['P'+str(h)] = diff(p)
        grad['Q'+str(h)] = diff(q,last=bool(h or not ag.factor))
        sync()
        durations[h]=perf_counter()-start
        values['P'+str(h)]=p.detach()
        values['Q'+str(h)]=q.detach()
        if h==0 and ag.factor:
            values['M0']=xm.mean(0).detach()
            grad['M0']=diff(xm.mean(0))
            grad['component_P']=diff((pm*xm.detach()).mean(0))
            grad['component_M']=diff((pm.detach()*xm).mean(0),last=True)
            torch.testing.assert_close(grad['Q0'],grad['component_P']+grad['component_M'],atol=1e-5,rtol=1e-4)
    def export(data):
        out={k:v.detach().cpu().numpy() for k,v in data.items()}
        if not all(np.isfinite(v).all() for v in out.values()):
            raise FloatingPointError('Nonfinite safety prediction or gradient')
        return out
    return export(grad),export(values),durations


def candidates(rows,base,grad,extra_actor=None):
    """Matched exact radii. A blocked or numerically degenerate gradient becomes a baseline no-op."""
    result={'base':base}
    if extra_actor is not None:
        result['own_actor']=extra_actor
    x=base.astype(np.float64)
    for rep in range(REPEATS):
        angles=np.array([np.random.default_rng([EVAL_SEED,r['map_id'],r['agent_slot'],r['tick'],rep])
                      .uniform(0,2*np.pi,128) for r in rows])
        proposed=x[:,None,:]+RADIUS*np.stack([np.cos(angles),np.sin(angles)],-1)
        ok=(abs(proposed)<=1).all(-1)
        if not ok.any(-1).all():
            raise RuntimeError('No feasible matched random action')
        result['rand'+str(rep)]=proposed[np.arange(len(ok)),ok.argmax(-1)].astype(np.float32)
    for key,g in grad.items():
        if key.startswith('component'):
            continue
        g=g.astype(np.float64)
        length=np.linalg.norm(g,axis=-1)
        nz=length>SPEC['min_gradient_norm']
        delta=g*(RADIUS/np.where(nz,length,1.0))[:,None]
        for name,sign in [('decrease',-1),('reverse',1)]:
            proposal=x+sign*delta
            valid=nz&(abs(proposal)<=1).all(-1)
            result[key+'_'+name]=np.where(valid[:,None],proposal,x).astype(np.float32)
    for k,y in result.items():
        if not np.isfinite(y).all() or (abs(y)>1).any():
            raise ValueError('Invalid perturbation')
        if k not in ('base','own_actor'):
            norm=np.linalg.norm(y.astype(float)-x,axis=-1)
            if not ((abs(norm-RADIUS)<1e-6)|((not k.startswith('rand'))&(norm==0))).all():
                raise ValueError('Perturbed controls exceed configured L2 tolerance')
    return result


class Forks:
    def __init__(self,cfg,records):
        self.rows=[r for r,_,_ in records]
        self.batch=[(r,s) for r,s,_ in records]
        self.obs=np.stack([obs for _,_,obs in records])
        self.targets=(np.arange(len(self.rows)),np.array([r['agent_slot'] for r in self.rows]))
        self.seed=EVAL_SEED+self.rows[0]['snapshot']
        self.env=fleet(cfg,[r['map_id'] for r in self.rows])
        self.libc=rng_copy()
        self.active=self.env.active_mask.astype(bool)
        restore(self.env,self.batch)
        if not np.array_equal(self.env.actor_observations()[self.targets],self.obs):
            raise ValueError('Native snapshot did not restore')

    @torch.no_grad()
    def joint_controls(self,agent):
        restore(self.env,self.batch)
        torch.manual_seed(self.seed)
        controls=np.zeros((*self.active.shape,2),np.float32)
        controls[self.active]=policy_actions(agent,self.env.actor_observations()[self.active],deterministic=True)
        return controls

    @torch.no_grad()
    def roll(self,ag,initial,first_a,enabled):
        env,ii=self.env,self.targets
        restore(env,self.batch)
        rng_copy(self.libc)
        torch.manual_seed(self.seed)
        actions=initial.copy()
        actions[ii]=first_a
        live=enabled.copy()
        col,off,reached=np.zeros((3,env.size),bool)
        frames,first,steps=np.zeros((3,env.size),int)
        cost,speed=np.zeros((2,env.size),float)
        for k in range(env.max_steps):
            if not live.any():
                break
            if k:
                # Fixed batch shape across forks. Every active peer follows its own subsequent observations.
                actions[self.active]=policy_actions(ag,env.actor_observations()[self.active],deterministic=True)
            out=env.step_all_agents(actions,live)
            event=out['events'][ii]
            hit=live & (event!=0)
            col |= live & (event==1)
            off |= live & (event==2)
            first[(first==0)&hit]=k+1
            cost+=hit*(GAMMA**k)
            frames+=hit
            steps+=live
            speed[live]+=out['kinematics']['speed_mps'][ii][live]
            reached|=live & out['reached'][ii]
            end=out['terminated'][ii] | out['truncated'][ii]
            if not np.array_equal(live & end,live & (out['reached'][ii] | out['time_limit'][ii])):
                raise ValueError('First-life boundary changed')
            live &= ~end
        if live.any():
            raise ValueError('Unfinished counterfactual')
        return dict(collision=col,offroad=off,incident=col|off,cost=cost,frames=frames,
                    first_incident=first,safe=reached&~col&~off,success=reached,
                    timeout=~reached,steps=steps,speed=speed/np.maximum(1,steps))

    def run(self,agent,probe,reference):
        own=self.joint_controls(agent)
        initial=np.stack([r[3] for _,r in self.batch])
        z=agent.model.encode(torch.as_tensor(self.obs,device=agent.device),None).detach()
        if not np.array_equal((90*z[:,-1]).round().cpu().numpy(),[90-r['tick'] for r in self.rows]):
            raise ValueError('Action-time horizon mismatch')
        raw={}
        for protocol,bg,controls in [('common',reference,initial),('own',agent,own)]:
            anchor=controls[self.targets]
            grad,values,seconds=gradients(agent,probe,z,anchor)
            acts=candidates(self.rows,anchor,grad,own[self.targets] if protocol=='common' else None)
            results={}
            for arm,a in acts.items():
                live=(a!=anchor).any(-1) if arm!='base' else np.ones(len(self.obs),bool)
                result=self.roll(bg,controls,a,live)
                if arm!='base':
                    for key,v in result.items():
                        v[~live]=results['base'][key][~live]
                results[arm]=result
            raw[protocol]=dict(actions=acts,outcomes=results,grad=grad,values=values,seconds=seconds)
        return raw


def branch(group):
    records=read(STORE/'snapshots.pt')
    agent=load_model(group)
    probe=fit(group,agent)
    reference=load_agent('R',300000)[0]
    start=perf_counter()
    for k in range(0,len(records),BATCH):
        path=STORE/f'{group}_{k:04d}.pt'
        if path.exists():
            continue
        br=Forks(agent.cfg,records[k:k+BATCH])
        try:
            raw=br.run(agent,probe,reference)
        finally:
            br.env.close()
        atomic_torch_save(dict(ids=[r['snapshot'] for r in br.rows],group=group,raw=raw),path)
        print(group, 'paired forks',k+len(br.rows),'/',len(records),'in',round(perf_counter()-start,2),'s',flush=True)


def common_pool(d):
    """Deduplicate exact controls, keeping all distinct actions including those with tied outcomes."""
    first=d['A']
    for g in GROUPS[1:]:
        for k in ('base','rand0','rand1'):
            if not np.array_equal(d[g]['actions'][k],first['actions'][k]):
                raise ValueError('First-action pairing failed '+g+' '+k)
            for name,v in first['outcomes'][k].items():
                if not np.array_equal(d[g]['outcomes'][k][name],v):
                    raise ValueError('Unmatched reference continuation '+g+' '+name)
    arms=[(g,k) for g in GROUPS for k in d[g]['actions'] if g=='A' or k not in ('base','rand0','rand1')]
    actions=np.stack([d[g]['actions'][k] for g,k in arms],axis=1)
    labels={v:np.stack([d[g]['outcomes'][k][v] for g,k in arms],axis=1) for v in first['outcomes']['base']}
    keep=np.ones(actions.shape[:2],bool)
    for i in range(1,len(arms)):
        duplicates=(actions[:,:i]==actions[:,i:i+1]).all(-1)
        if duplicates.any():
            for arr in labels.values():
                if not np.array_equal(arr[:,:i][duplicates],np.broadcast_to(arr[:,i:i+1],duplicates.shape)[duplicates]):
                    raise ValueError('Duplicate first actions must share a real outcome')
            keep[:,i]=~duplicates.any(1)
    return dict(arms=arms,actions=actions,keep=keep,outcomes=labels)


@torch.no_grad()
def scores(agent,probe,obs,actions):
    n,m=actions.shape[:2]
    z=agent.model.encode(torch.as_tensor(obs,device=agent.device),None)
    zs=z[:,None,:].expand(n,m,-1).flatten(0,1)
    a=torch.as_tensor(actions,device=agent.device).flatten(0,1)
    output={}
    for h in (0,1,3):
        if h==0:
            pi,mi,qi=safety_members(agent,zs,a)
            p,q=pi.mean(0),qi.mean(0)
            if agent.factor:
                output['M0']=mi.mean(0)
        else:
            p,q=safety_rollout(agent,probe,zs,a,h)
        output['P'+str(h)]=p
        output['Q'+str(h)]=q
    result={k:v.view(n,m).cpu().numpy() for k,v in output.items()}
    if not all(np.isfinite(v).all() for v in result.values()):
        raise FloatingPointError('Nonfinite candidate scores')
    return result


def rank():
    agents={g:load_model(g) for g in GROUPS}
    probes={g:fit(g,ag) for g,ag in agents.items()}
    records=read(STORE/'snapshots.pt')
    for k in range(0,len(records),BATCH):
        path=STORE/f'rank_{k:04d}.pt'
        if path.exists():
            continue
        chunks={g:read(STORE/f'{g}_{k:04d}.pt') for g in GROUPS}
        ids=[r['snapshot'] for r,_,_ in records[k:k+BATCH]]
        if not all(v['ids']==ids for v in chunks.values()):
            raise ValueError('Native state alignment error')
        obs=np.stack([o for _,_,o in records[k:k+BATCH]])
        pool=common_pool({g:c['raw']['common'] for g,c in chunks.items()})
        result=dict(ids=ids,common=pool,scores={})
        for g,ag in agents.items():
            common=scores(ag,probes[g],obs,pool['actions'])
            own=chunks[g]['raw']['own']
            acts=np.stack(list(own['actions'].values()),1)
            result['scores'][g]=dict(common=common,own=scores(ag,probes[g],obs,acts))
        atomic_torch_save(result,path)
        print('common-pool ranking',k+len(ids),'/',len(records),flush=True)
