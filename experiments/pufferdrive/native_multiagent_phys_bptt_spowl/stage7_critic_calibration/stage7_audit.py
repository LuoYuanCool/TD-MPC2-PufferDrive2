"""One final scene-clustered calibration audit on saved, matched native branches."""
from collections import defaultdict
from time import monotonic

import numpy as np
import torch

from stage7_collect import OUT, GAMMA, SEED, collect_split, encode, open_batch, observed_step, proposals
from stage7_split import freeze
from stage7_values import FIT, GATE, CKPT, calibration, prepare
from replay_h5 import load_models
from terminal_audit import mean, snapshot, restore
from archive61 import read, write
from planner import Transition
from replay4 import history_np
from values import head_values, corr, ranks, statistics
from common import math

KINDS = ('implicit','P0','P1')
AUDIT_DIR = OUT/'data/planner_audit'


def tensor(agent,v):
    return torch.as_tensor(v,device=agent.device)


def fork(agent,env,active,actions):
    n,h = actions.shape[:2]
    live = active.copy()
    finite = np.zeros((n,2))
    prefix = np.zeros_like(finite)
    timeout_factor = np.zeros_like(finite)
    end_x = np.zeros_like(env.obs)
    last_x = np.zeros_like(env.obs)
    last = np.zeros(n,dtype=int)
    alive_h = np.zeros(n,bool)
    for t in range(env.max_steps):
        if not live.any():
            break
        action = actions[:,t] if t<h else mean(agent,encode(agent,env.obs)).cpu().numpy()
        post,rc,terminated,truncated,_ = observed_step(env,action,live)
        finite[live] += rc[live]*GAMMA**t
        if t<h:
            prefix[live] += rc[live]*GAMMA**t
        if t==h-1:
            alive_h = live & ~terminated
            end_x[alive_h] = post[alive_h]
        ended = live & (terminated|truncated)
        last_x[ended] = post[ended]
        last[ended] = t+1
        timeouts = live & truncated & ~terminated
        timeout_factor[timeouts] = GAMMA**(t+1)
        live &= ~ended
    if live.any():
        raise RuntimeError('Incomplete audit fork')
    final_z = encode(agent,last_x)
    common_bootstrap = head_values(agent,final_z,mean(agent,final_z),True).cpu().numpy()*timeout_factor
    z_h = encode(agent,end_x)
    return finite,prefix,common_bootstrap,z_h,alive_h,last,timeout_factor[:,0]>0


def imagine(agent,net,kind,obs,history,valid,prev,active,actions):
    x,prev,hist,mask,seen = [tensor(agent,v) for v in (obs,prev,history,valid,active)]
    z = agent.model.encode(x,None)
    alive = torch.ones(len(x),1,device=x.device,dtype=torch.bool)
    total = torch.zeros(len(x),2,device=x.device)
    if kind!='implicit':
        transition = Transition(agent,net,kind,x,hist,mask,prev,seen)
        transition.start(1)
    for t,a in enumerate(tensor(agent,actions).unbind(1)):
        r = math.two_hot_inv(agent.model.reward(z,a,None),agent.cfg)
        c = agent.cost_values(z,a,'cost_heads')
        rc = torch.cat((r,c),-1)*z.new_tensor(GAMMA**t)
        total += torch.where(alive,rc,0.)
        z = agent.model.next(z,a,None) if kind=='implicit' else transition.move(a[:,None]).squeeze(1)
        alive &= agent.model.termination(z,None)<=.5
    return z,alive,total


def paired_forecasts(pre,post,net,obs,hist,mask,prev,active,actions,z_real,valid_h):
    h = actions.shape[1]
    result = {}
    z0 = encode(pre,obs)
    a0 = tensor(pre,actions[:,0])
    real_det = mean(pre,z_real)
    rollouts = {kind:imagine(pre,net,kind,obs,hist,mask,prev,active,actions) for kind in KINDS} if h>1 else {}
    for tag,agent in [('pre',pre),('post',post)]:
        if h==1:
            q = head_values(agent,z0,a0).cpu().numpy()
            result[tag] = {k:dict(sequence=q) for k in KINDS}
            continue
        real = head_values(agent,z_real,real_det).cpu().numpy()
        result[tag] = {}
        for k,(z,alive,windows) in rollouts.items():
            end = head_values(agent,z,mean(agent,z))
            sequence = windows+torch.where(alive,end,0.)*z.new_tensor(GAMMA**h)
            fixed_end = head_values(agent,z,real_det)
            result[tag][k] = dict(sequence=sequence.cpu().numpy(),endpoint=end.cpu().numpy(),
                                  same_action_endpoint=fixed_end.cpu().numpy(),real_endpoint=real,
                                  gate=alive.cpu().numpy()[:,0])
    return result


@torch.no_grad()
def block(pre,post,net,rows,seed,remain):
    env = open_batch(pre,rows,seed,None)
    try:
        active = np.asarray([r['distance']>=2 for r in rows])
        for tick in range(5):
            old = env.obs.copy()
            previous = mean(pre,encode(pre,env.obs)).cpu().numpy()
            _,_,term,trunc,_ = observed_step(env,previous,active)
            active &= ~(term|trunc)
        active[np.flatnonzero(active)[remain:]] = False
        if not active.any():
            return [],0
        obs = env.obs.copy()
        hist,mask = history_np(old,obs,previous,active)
        snap = snapshot(env)
        rng = np.random.default_rng(seed)
        result = []
        actor_now = mean(pre,encode(pre,obs)).cpu().numpy()
        for h in FIT['audit_horizons']:
            unique = [set() for _ in rows]
            for source in KINDS:
                restore(env,snap)
                candidates,ids,valid = proposals(pre,net,source,h,obs,old,previous,active,seed)
                picked = [[] for _ in rows]
                for lane in np.flatnonzero(active):
                    elite = ids[lane,valid[lane]]
                    other = np.setdiff1d(np.arange(candidates.shape[1]),elite)
                    picked[lane] = [(int(i),'elite') for i in elite[:2]]
                    picked[lane].extend((int(i),'nonelite') for i in rng.choice(other,2,replace=False))
                for j in range(4):
                    on = active & np.asarray([j<len(p) for p in picked])
                    actions = np.zeros((len(rows),h,2),np.float32)
                    for i in np.flatnonzero(on):
                        idx,_ = picked[i][j]
                        actions[i] = candidates[i,idx]
                        action_key = actions[i].tobytes()
                        if action_key in unique[i]:
                            on[i] = False
                        unique[i].add(action_key)
                    if not on.any():
                        continue
                    restore(env,snap)
                    finite,prefix,tail,z_h,alive_h,last,timeout = fork(pre,env,on,actions)
                    scores = paired_forecasts(pre,post,net,obs,hist,mask,previous,active,actions,z_h,alive_h)
                    for i in np.flatnonzero(on):
                        idx,priority = picked[i][j]
                        result.append(dict(scenario_id=rows[i]['scenario_id'],target_track_id=rows[i]['target_track_id'],
                            horizon=h,generator=source,selection=priority,candidate_index=idx,prefix=actions[i].tolist(),
                            normalized_first_l2=float(np.linalg.norm(actions[i,0]-actor_now[i])),
                            observed_value=finite[i].tolist(),common_value=(finite[i]+tail[i]).tolist(),
                            prefix_contribution=prefix[i].tolist(),timeout=bool(timeout[i]),length=int(last[i]),
                            has_terminal_endpoint=bool(alive_h[i]),scores={v:{k:{f:s[i].tolist() for f,s in model.items()}
                                for k,model in models.items()} for v,models in scores.items()}))
        return result,int(active.sum())
    finally:
        env.close()


def rank_by_scene(pred,truth,ids):
    data = {}
    for j,name in enumerate(('reward','cost')):
        sign = 1 if j==0 else -1
        stats,regrets,kendall = [],[],[]
        for scene in np.unique(ids):
            x,y = pred[ids==scene,j]*sign,truth[ids==scene,j]*sign
            rho = corr(ranks(x),ranks(y))
            if rho is not None:
                stats.append(rho)
            l,r = np.triu_indices(len(x),1)
            i,k = np.sign(x[l]-x[r]),np.sign(y[l]-y[r])
            den = np.sqrt((i!=0).sum()*(k!=0).sum())
            if den>0:
                kendall.append(float((i*k).sum()/den))
            regrets.append(float(y.max()-y[x==x.max()].mean()))
        data[name]=dict(informative_spearman=len(stats),informative_kendall=len(kendall),
                        spearman=np.mean(stats) if stats else None,kendall_b=np.mean(kendall) if kendall else None,
                        top1_regret=np.mean(regrets))
    return data


def safety(before,after,truth,ids):
    danger = truth>GATE['cost_limit']
    unique,ix = np.unique(ids,return_inverse=True)
    totals = []
    for pred in (before,after):
        safe = pred<=GATE['cost_limit']
        totals.append(np.stack([np.bincount(ix,weights=m,minlength=len(unique)) for m in (
            danger&safe,safe,danger,np.ones_like(danger))],axis=-1))
    draw = np.random.default_rng(SEED).integers(len(unique),size=(20000,len(unique)))

    def ratio(top,bottom):
        return np.divide(top,bottom,out=np.full(np.shape(top),np.nan),where=bottom>0)

    def ci(v):
        v = v[np.isfinite(v)]
        return np.quantile(v,[.025,.975]).tolist() if len(v) else [None,None]

    out,sampled = {},[]
    for v,table in zip(('pre','post'),totals):
        miss,safe,dangerous,all_rows = map(int,table.sum(0))
        m,s,d,n = table[draw].sum(1).T
        a,b,c = ratio(m,s),ratio(m,d),ratio(s,n)
        sampled.append((a,b,c))
        out[v] = dict(false_safe_n=miss,predicted_safe_n=safe,true_dangerous_n=dangerous,candidates=all_rows,
                      false_safe_rate=miss/safe if safe else None,dangerous_miss_rate=miss/dangerous if dangerous else None,
                      predicted_safe_coverage=safe/all_rows,false_safe_ci=ci(a),dangerous_miss_ci=ci(b),coverage_ci=ci(c))
    out['post_minus_pre_ci'] = dict(zip(('false_safe_rate','dangerous_miss_rate','predicted_safe_coverage'),
                                         (ci(b-a) for a,b in zip(*sampled))))
    return out


def summarize(rows):
    out = {}
    for h in FIT['audit_horizons']:
        view = out[str(h)] = {}
        for kind in KINDS:
            subset = [r for r in rows if r['horizon']==h and (h!=1 or r['generator']==kind)]
            ids = np.asarray([r['scenario_id'] for r in subset])
            truth = np.asarray([r['common_value'] for r in subset])
            finite = np.asarray([r['observed_value'] for r in subset])
            timeout = np.asarray([r['timeout'] for r in subset])
            score = lambda version,field:np.asarray([r['scores'][version][kind][field] for r in subset])
            versions = {x:score(x,'sequence') for x in ('pre','post')}
            metrics = view[kind] = dict(scenes=len(np.unique(ids)),candidates=len(ids),
                                       sequence_safety=safety(versions['pre'][:,1],versions['post'][:,1],truth[:,1],ids),
                                       finite_safety_diagnostic=safety(versions['pre'][:,1],versions['post'][:,1],finite[:,1],ids))
            for v,x in versions.items():
                metrics[v] = dict(sequence_ranking=rank_by_scene(x,truth,ids),sequence_cost=statistics(x[:,1],truth[:,1]),
                                  sequence_reward=statistics(x[:,0],truth[:,0]),
                                  finite_timeout_diagnostic=[statistics(x[timeout,j],finite[timeout,j]) for j in (0,1)])
            if h==1:
                continue
            good = np.asarray([r['has_terminal_endpoint'] for r in subset])
            tail = (truth[good]-np.asarray([r['prefix_contribution'] for r in subset])[good])/GAMMA**h
            for v in versions:
                m = metrics[v]
                actual = score(v,'real_endpoint')[good]
                pred = score(v,'endpoint')[good]
                fixed = score(v,'same_action_endpoint')[good]
                m['termination_gate_rate'] = float(np.mean(~score(v,'gate')))
                m['value_decomposition'] = {
                    name:dict(total=statistics(pred[:,j],tail[:,j]),critic=statistics(actual[:,j],tail[:,j]),
                              model=statistics(pred[:,j],actual[:,j]),same_action_model=statistics(fixed[:,j],actual[:,j]))
                    for j,name in enumerate(('reward','cost'))}
            if good.any():
                metrics['terminal_safety'] = safety(score('pre','endpoint')[good,1],score('post','endpoint')[good,1],
                                                    tail[:,1],ids[good])
    return out


def run():
    start = monotonic()
    if (OUT/'results/gate_a.json').exists() or (OUT/'results/planner_terminal_audit.json').exists():
        raise RuntimeError('Formal audit outputs already exist')
    assert CKPT.exists() and (OUT/'results/fit.json').exists()
    plan = freeze()
    agent, net = load_models(False)
    torch.set_float32_matmul_precision('high')
    collect_split(agent,net,plan,'cal_audit')
    post, unused = load_models(False)
    del unused
    post.model.load_state_dict(torch.load(CKPT,map_location='cpu',weights_only=True)['model'])
    AUDIT_DIR.mkdir(parents=True,exist_ok=True)
    results,n = [],0
    for offset in range(0,len(plan['cal_audit']),16):
        path = AUDIT_DIR/f'{offset:04d}.json'
        if path.exists():
            shard = read(path)
        else:
            raw,scenes = block(agent,post,net,plan['cal_audit'][offset:offset+16],SEED+20000+offset,
                               GATE['original_audit']['scenes']-n)
            shard = dict(rows=raw,scenes=scenes)
            write(path,shard)
        n += shard['scenes']
        results.extend(shard['rows'])
        print(f'Planner-Terminal Audit {n} scenes, {len(results)} unique branches',flush=True)
        if n==GATE['original_audit']['scenes']:
            break
    assert n==GATE['original_audit']['scenes']
    out = dict(scenes=n,candidates=len(results),horizons=summarize(results),seconds=monotonic()-start,
               protocol='Frozen original planner proposes candidates. Both Critic snapshots score identical candidates and native branches. All five decoded online heads averaged. K=1 gives single-action Q/C, K=3/4/5 gives sequence scores with deterministic continuation. Safety uses common original target tails on timeouts.')
    z,data,diag = prepare(OUT/'data/cal_audit',agent.device)
    gate = calibration(agent,z,data,diag)
    write(OUT/'results/planner_terminal_audit.json',out)
    write(OUT/'results/gate_a.json',gate)
    print('CRITIC_CALIBRATION_GATE_A',gate['gate'],flush=True)


if __name__ == '__main__':
    run()
