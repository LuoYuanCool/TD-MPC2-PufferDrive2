"""Check 0.1. Read-only gradients on replay anchors and a nondegenerate FD64 clone."""
from collections import defaultdict
from copy import deepcopy

import numpy as np
import torch

from assets import (OUT, SEED, audit_cache, draw, frozen_partner, master_agent, matches,
                    physical_model, saved_replay, stats, write)
from segmented import Segmented, W_GEO, geometry
from replay4 import history_np
from association import associations, matcher, probe, steps
from graybox import history_next

HORIZONS = (1,3,5)
WEIGHTS = (0,1)
FD_STEPS = (1e-5,1e-6,1e-7)


def as_batch(replay,rows,device,dtype=torch.float32):
    return tuple(torch.as_tensor(replay[k][rows],device=device,
                  dtype=torch.bool if k in ('has','has_previous') else dtype)
                 for k in ('start_obs','history','has','previous','has_previous'))


def vector(tensors):
    return torch.cat([t.reshape(-1) for t in tensors])


def grad(loss,params,retain=True):
    return vector(torch.autograd.grad(loss,params,retain_graph=retain))


def scalar(x):
    return float(x.detach())


def cosine(x,y):
    denominator = x.norm()*y.norm()
    return scalar(x.dot(y)/denominator) if scalar(denominator)>1e-25 else None


def boot_risk(raw,ids):
    return {name:stats(values,ids) for name,values in raw.items()}


def physical_fixtures(objective,batch,replay,ids):
    x,h,has,a,valid = batch
    net = objective.net
    past,eff,mover = net.initial(x,h,has,torch.zeros_like(has))
    gen = torch.Generator(device=x.device).manual_seed(SEED+1)
    order = torch.randperm(31,device=x.device,generator=gen)
    ego,partner,road = objective.phys.split(x)
    swapped = torch.cat((ego,partner[:,order].flatten(1),road.flatten(1)),1)
    pr = objective.P1_frozen_params(ego,partner,road,past,eff,mover)
    pe = objective.P1_frozen_params(ego,partner[:,order],road,past[:,order],eff[:,order],mover[:,order])
    permutation = max(scalar((u[:,order]-v).abs().max()) for u,v in zip(pr,pe,strict=True))
    post,vel,_,_ = objective.physical_step(x,a,past,eff,mover)
    alt,v2,_,_ = objective.physical_step(swapped,a,past[:,order],eff[:,order],mover[:,order])
    p1 = objective.phys.costs(x,post,a,a,valid,vel)
    p2 = objective.phys.costs(swapped,alt,a,a,valid,v2)
    scalar_permutation = max(scalar((p-q).abs().max()) for p,q in zip(p1,p2,strict=True))
    encoder = scalar((objective.Encoder_frozen_params(x)-objective.Encoder_frozen_params(swapped)).abs().max())

    risk = []
    none = x[:3].clone()
    none[:,8:225] = 0
    none[1:,2] = .12
    none[1:,8:15] = none.new_tensor([-.999,0,.24,.13,1,0,0])
    setup = torch.zeros_like(h[:3])
    setup[2,0,0]=.1
    detected = torch.zeros_like(has[:3])
    detected[2,0]=True
    incoming,slot,mode = net.initial(none,setup,detected,torch.zeros_like(detected))
    control = torch.zeros_like(a[:3]).requires_grad_(True)
    out,v,next_hist,screen = objective.physical_step(none,control,incoming,slot,mode)
    r,c = objective.phys.costs(none,out,control,a[:3],torch.zeros_like(valid[:3]),v)
    (g,) = torch.autograd.grad((r+c).sum(),control)
    check = dict(empty_partner_padding=bool((out[0,8:225]==0).all()),crossed_50m=not bool(screen[1,0]),
                 mover_true_and_false=bool(mode[2,0] and not mode[1,0]),finite=bool(torch.isfinite(g).all() and torch.isfinite(next_hist).all()),
                 first_frame_mask=True)

    # Replay real adjacent frames through the two history formulas, retaining
    # Hungarian correspondence and using the same measured frame transform.
    old,new = replay['obs'][:256,0],replay['obs'][:256,1]
    act = replay['action'][:256,1]
    reference,mask = history_np(old,new,act,np.ones(len(old),bool))
    reconstructed = np.zeros_like(reference)
    for j,(xs,ys,u) in enumerate(zip(old,new,act,strict=True)):
        p,q = probe.partner(xs),probe.partner(ys)
        m = matcher.ego_replay(xs,u)
        for i,k in associations(p,q,m)[0].items():
            d,_ = steps(p[i],q[k],m)
            computed = history_next(torch.tensor(d[:2],dtype=torch.float64),torch.tensor(d[2],dtype=torch.float64),
                                    torch.tensor(q[k,6],dtype=torch.float64),torch.tensor(p[i,6],dtype=torch.float64))
            reconstructed[j,k] = computed.numpy()
    delta = np.max(abs(reconstructed-reference),axis=(1,2))
    return dict(neighbor_equivariance=permutation,scalar_invariance=scalar_permutation,encoder_invariance=encoder,
                real_history_max=float(delta.max()),real_matched_slots=int(mask.sum()),
                history_error=stats(delta,ids[:len(delta)]),edge_fixtures=check)


def compare_fd(auto,result):
    arr_a = np.asarray(auto,dtype=float)
    arr_b = np.asarray(result,dtype=float)
    den = np.linalg.norm(arr_a)*np.linalg.norm(arr_b)
    return dict(cosine=float(arr_a@arr_b/den) if den else None,
                relative_error=float(np.linalg.norm(arr_a-arr_b)/max(np.linalg.norm(arr_a),1e-20)))


def fd64(saved,net,phys,replay,ids):
    clone = master_agent(saved,5)
    model = clone.model.double()
    generator = torch.Generator(device=clone.device).manual_seed(SEED+7)
    with torch.no_grad():
        for head in (model._Qs,model.cost_heads,model.cost_values):
            w = head.params['2','weight']
            w.copy_(.001*torch.randn(w.shape,dtype=w.dtype,device=w.device,generator=generator))
        model.lagrange_multiplier.fill_(1.)
        model.penalty_multiplier.fill_(.4)
    b = Segmented(clone,deepcopy(net).double(),deepcopy(phys).double(),model=model)
    selected = np.flatnonzero(replay['has'].any(1) & (np.linalg.norm(replay['start_obs'][:,:2],axis=-1)>.04))
    take = []
    found = set()
    for row in selected:
        if ids[row] not in found:
            found.add(ids[row])
            take.append(row)
        if len(take)==8:
            break
    assert len(take)==8
    batch = as_batch(replay,take,clone.device,torch.float64)
    param = dict(model._pi.named_parameters())
    actor_directions = []
    for _ in range(5):
        # Keep dense architecture-scale directions and normalize over all parameters.
        v = {k:torch.randn(p.shape,dtype=p.dtype,device=p.device,generator=generator) for k,p in param.items()}
        length = vector(v.values()).norm()
        actor_directions.append({k:p/length for k,p in v.items()})
    eps = torch.randn((6,len(take),2),dtype=torch.float64,device=clone.device,generator=generator)
    scale = model.cost_limit.new_tensor(1.)
    out = {}
    for h in HORIZONS:
        for w in WEIGHTS:
            path = b.rollout(*batch,h,eps=eps,record_risk=False)
            ga = grad(b.objective(path,w,scale)['total'],tuple(param.values()),False)
            actor = [scalar(ga.dot(vector(v.values()))) for v in actor_directions]
            actions = path.action[:h].detach().clone().requires_grad_(True)
            physical_path = b.rollout(*batch,h,eps=eps,fixed=actions,record_risk=False)
            loss = (-physical_path.physical_return+W_GEO*physical_path.geometric_cost).mean()
            (direct,) = torch.autograd.grad(loss,actions)
            ds = [torch.randn(actions.shape,dtype=actions.dtype,device=actions.device,generator=generator) for _ in range(7)]
            for j in range(3):
                ds[j][1:] = 0.
            ds = [x/x.norm() for x in ds]
            da = [scalar((direct*x).sum()) for x in ds]
            diff = {}
            with torch.no_grad():
                for delta in FD_STEPS:
                    pp,aa = [],[]
                    for v in actor_directions:
                        def eval_actor(sign):
                            moved = {name:x+sign*delta*v[name] for name,x in param.items()}
                            t = b.rollout(*batch,h,eps=eps,actor_params=moved,record_risk=False)
                            return b.objective(t,w,scale)['total']
                        pp.append(scalar((eval_actor(1)-eval_actor(-1))/(2*delta)))
                    for v in ds:
                        def eval_action(sign):
                            t = b.rollout(*batch,h,eps=eps,fixed=actions+sign*delta*v,record_risk=False)
                            return (-t.physical_return+W_GEO*t.geometric_cost).mean()
                        aa.append(scalar((eval_action(1)-eval_action(-1))/(2*delta)))
                    diff[str(delta)] = dict(actor=compare_fd(actor,pp),action_all=compare_fd(da,aa),
                                            action_0=compare_fd(da[:3],aa[:3]))
            inp = batch[0].detach().clone().requires_grad_(True)
            act = actions.detach().clone().requires_grad_(True)
            chain = {}
            for name,detach in [('B',True),('C',False)]:
                t = b.rollout(inp,*batch[1:],h,eps=eps,fixed=act,detached=detach,record_risk=False)
                def reach(y):
                    r = torch.autograd.grad(y.sum(),(inp,act),allow_unused=True,retain_graph=True)
                    return [scalar(v.norm()) if v is not None else 0. for v in (r[0],r[1][0] if r[1] is not None else None)]
                chain[name] = dict(Q_term=reach(t.q_term),C_tail=reach(t.cost_tail))
            out[f'{h}/{w}'] = dict(steps=diff,terminal_chain=chain,N_scenes=len(take))
    return out


def main():
    audit_cache()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    saved = saved_replay()
    agent = master_agent(saved,5)
    device = agent.device
    net,phys = frozen_partner(device),physical_model(device)
    objective = Segmented(agent,net,phys)
    print('Reading 32 x 256 replay windows',flush=True)
    replay = draw(saved)
    ids,native = matches(saved,replay)
    replay['start_obs'] = replay['obs'][:,0]
    with torch.no_grad():
        post = torch.as_tensor(replay['obs'][:,1:],device=device)
        predicted = phys.goal(post).cpu().numpy()
    truth = replay['terminated'][:,1:].astype(bool)
    native.update(physical_goal_errors=int(np.count_nonzero(predicted!=truth)),
                  physical_goal=stats((predicted==truth).mean(1),ids),physical_positive=int(predicted.sum()))
    print('Native terminal check', {k:v for k,v in native.items() if k!='physical_goal'},flush=True)
    fixtures = physical_fixtures(objective,as_batch(replay,slice(0,64),device),replay,ids)
    print('History/slot fixtures',fixtures,flush=True)
    initial_scale = agent.scale.value.detach().clone()
    params = tuple(agent.model._pi.parameters())
    module_params = list(agent.model.parameters())+list(net.parameters())
    versions = [p._version for p in module_params]
    gen = torch.Generator(device=device).manual_seed(SEED+2)
    all_rows = defaultdict(list)
    raw = defaultdict(lambda:defaultdict(list))
    for i in range(32):
        index = slice(256*i,256*(i+1))
        args = as_batch(replay,index,device)
        eps = torch.randn((6,256,2),generator=gen,device=device)
        for h in HORIZONS:
            c = objective.rollout(*args,h,eps=eps)
            b = objective.rollout(*args,h,eps=eps,detached=True,record_risk=False)
            err_fwd = max(scalar((getattr(b,k)-getattr(c,k)).abs().max())
                          for k in ('observation','physical_return','geometric_cost','window_cost','q_term','cost_tail','action','entropy_window','entropy_term'))
            assert torch.equal(b.masks,c.masks)
            risks = c.risks.detach()
            by_name = dict(zip(('r_ttc','r_car','r_edge'),risks.unbind(-1)))
            for name,value in by_name.items():
                raw[h][name].extend(value.mean(0).cpu().tolist())
                raw[h][name+'_suppression'].extend((value>.95).float().mean(0).cpu().tolist())
            raw[h]['pre_tanh_abs_mean'].extend(c.means.detach().abs().mean((0,2)).cpu().tolist())
            raw[h]['pre_tanh_abs_p95'].extend(c.means.detach().abs().transpose(0,1).flatten(1).quantile(.95,dim=1).cpu().tolist())
            raw[h]['std'].extend(c.std.detach().mean((0,2)).cpu().tolist())
            saturated = (c.action.detach().abs()>.95).float()
            for name,arr in [('acc_saturation',saturated[:,:,0]),('steer_saturation',saturated[:,:,1]),('action_saturation',saturated.mean(-1))]:
                raw[h][name].extend(arr.mean(0).cpu().tolist())
            # Component derivatives with respect to the actual B x H action tensor.
            fixed = c.action[:h].detach().clone().requires_grad_(True)
            x,hist,has,prev,prev_flag = args
            past,eff,mover = net.initial(x,hist,has,torch.zeros_like(has))
            kr = []
            for j in range(h):
                x,v,past,eff = objective.physical_step(x,fixed[j],past,eff,mover)
                r,_ = geometry(phys,x,v)
                kr.append(r*c.masks[j,:,None])
            rr = torch.stack(kr)
            for name,k in zip(by_name,range(3)):
                (g,) = torch.autograd.grad(rr[:,:,k].sum(),fixed,retain_graph=True)
                raw[h][name+'_action_grad'].extend(g.detach().transpose(0,1).flatten(1).norm(dim=1).cpu().tolist())
            del rr,kr
            for w in WEIGHTS:
                cc = objective.objective(c,w,initial_scale)
                bb = objective.objective(b,w,initial_scale,cc['kappa'])
                gc = grad(cc['total'],params)
                gb = grad(bb['total'],params)
                wc,tc = (grad(cc[k],params) for k in ('window','terminal'))
                wl,tl = (grad(bb[k],params) for k in ('window','terminal'))
                wt,tt = wc-wl,tc-tl
                parts = {k:grad(cc[k],params) for k in ('reward','geo','AL','entropy','AL_window','AL_tail')}
                err = dict(temporal=scalar((gc-(wl+wt+tl+tt)).abs().max()),
                           local=scalar((gb-wl-tl).abs().max()),
                           channels=scalar((gc-sum(parts[k] for k in ('reward','geo','AL','entropy'))).abs().max()),
                           al_pieces=scalar((parts['AL']-parts['AL_window']-parts['AL_tail']).abs().max()))
                numeric = sum(int((~torch.isfinite(v)).sum()) for v in (gc,gb,wl,tl,wt,tt,*parts.values()))
                norms = {k:scalar(v.norm()) for k,v in parts.items()}
                all_rows[f'{h}/{w}'].append(dict(batch=i,forward_error=max(err_fwd,scalar((cc['total']-bb['total']).abs())),
                    numeric_failures=numeric,gradient_error=err,C_total=scalar(gc.norm()),B_total=scalar(gb.norm()),
                    win_local=scalar(wl.norm()),win_temporal=scalar(wt.norm()),term_local=scalar(tl.norm()),term_temporal=scalar(tt.norm()),
                    cos_win_local_temporal=cosine(wl,wt),cos_local_temporal=cosine(wl+tl,wt+tt),cos_window_terminal=cosine(wc,tc),
                    **norms,rho_geo=norms['geo']/(norms['reward']+1e-12),rho_AL=norms['AL']/(norms['reward']+1e-12),
                    active_constraints=scalar(cc['kappa'])))
            del c,b,fixed
        print('Check 0.1 batch',i+1,'/32',flush=True)
        if (i+1)%4==0:
            write('check01_progress.json',dict(rows=all_rows,batches=i+1))
    assert all(p.grad is None and p._version==u for p,u in zip(module_params,versions,strict=True))
    assert torch.equal(agent.scale.value,initial_scale)
    print('Starting FP64 finite differences',flush=True)
    fd = fd64(saved,net,phys,replay,ids)
    np.savez_compressed(OUT/'check01_replay_anchors.npz',scenario_id=ids,**{k:replay[k] for k in
        ('index','obs','action','event','reward','terminated','truncated','episode','history','has','previous','has_previous')})
    telemetry = {h:boot_risk(r,ids) for h,r in raw.items()}
    summary = {}
    for key,rows in all_rows.items():
        norms = [r['C_total'] for r in rows]
        summary[key] = dict(grad_quantiles=np.percentile(norms,[50,95,99,100]).tolist(),
                    clip_rate=float(np.mean(np.asarray(norms)>20)),numeric=sum(v['numeric_failures'] for v in rows),
                    max_forward=max(v['forward_error'] for v in rows),
                    max_additive=max(max(v['gradient_error'].values()) for v in rows))
    write('check01.json',dict(N_scenes=len(np.unique(ids)),n_batches=32,seed=SEED,termination=native,fixtures=fixtures,
                summary=summary,per_batch=all_rows,telemetry=telemetry,fd=fd,
                master_parameters_modified=False,running_scale_modified=False,formal_optimizer_steps=0))


if __name__=='__main__':
    main()
