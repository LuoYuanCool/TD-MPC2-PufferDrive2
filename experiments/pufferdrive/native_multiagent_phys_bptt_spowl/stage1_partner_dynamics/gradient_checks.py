"""Graph capture and paired eight-way read-only gradient attribution."""
from time import perf_counter
import sys
import numpy as np
import torch
from stage1_paths import OUT,STAGE0,PHYS,RESULTS,MODES,read,save,open_snapshot,phys_params
from association import associations,matcher,probe,steps
from prepare_data import load_cache
from evaluate_offline import checkpoint
from gray_rollout import PartnerRollout
from graybox import assemble,history_next


def mean_actor(agent):
    encoder,state=agent.encoder_states()
    def act(x):
        z=torch.func.functional_call(encoder,state,(x,),strict=True)
        return agent.model._pi(z).chunk(2,dim=-1)[0].tanh()
    return act


def objective(agent,wm,obs,history,has,*,n=3,trace=None,key="111"):
    r,g=wm.rollout(obs,n,gamma=agent.discount,actor=mean_actor(agent),neighbor_history=history,
                   neighbor_has=has,trace=trace,key=key)
    return -r.mean()+wm.params.w_geo*g.mean()


def all_grads(loss,agent,net):
    actor=tuple(agent.model._pi.parameters())
    forbidden=tuple(agent.model._encoder.parameters())+(tuple(net.parameters()) if net is not None else ())
    grads=torch.autograd.grad(loss,actor+forbidden,allow_unused=True)
    assert all(g is None for g in grads[len(actor):])
    valid=grads[:len(actor)]
    assert all(p.grad is None for p in forbidden+actor)
    return torch.cat([v.flatten() for v in valid])


def checked_capture(agent,net,cache):
    from trainer.pufferdrive import CapturedUpdate
    wm=PartnerRollout(agent.physical,net)
    device=agent.device
    n=agent.cfg.batch_size
    assert n==256
    def args(start):
        data=[torch.tensor(cache[k][start:start+n],device=device) for k in ("obs","ego_prior","history","has")]
        return data[0][:,0].contiguous(),*data[1:]
    def update(x,a,h,has,task):
        loss=objective(agent,wm,x,h,has)
        g=all_grads(loss,agent,net)
        return loss.detach(),g
    one,two=args(0),args(n)
    eager1=update(*one,None)
    eager2=update(*two,None)
    distinct=not torch.equal(eager1[1],eager2[1])
    runner=CapturedUpdate(update,device)
    for _ in range(3):
        runner(*one)
    first=tuple(x.clone() for x in runner(*one))
    second=tuple(x.clone() for x in runner(*two))
    third=tuple(x.clone() for x in runner(*one))
    pairs=zip((*first,*second,*third),(*eager1,*eager2,*eager1),strict=True)
    errors=[float((a-b).abs().max()) for a,b in pairs]
    single=all_grads(objective(agent,wm,one[0],one[2],one[3],n=1),agent,net)
    all_finite=all(torch.isfinite(x).all().item() for x in (*first,*second,*third,single))
    direct=float(single.norm())
    multi=float(eager1[1].norm())
    interaction=None
    if net is not None:
        # Hold the first real observation fixed, change only its simulated
        # outgoing ego action. After transporting everyone, test whether the
        # next learned Step A has a gradient back to that preceding action.
        x=one[0]
        past,eff,mover=net.initial(x,one[2],one[3],torch.zeros_like(one[3]))
        b,y,s,*_=wm.neighbor_outputs(x,past,eff,mover)
        action=mean_actor(agent)(x)
        post,_,_=assemble(agent.physical,x,action,b,y,s)
        new_partner=post[:,8:225].unflatten(-1,(31,7))
        run_eff=((new_partner[...,3]>1e-6) if net.use_history else torch.zeros_like(eff))
        nxt=history_next(b,y,s,x[:,8:225].unflatten(-1,(31,7))[...,6])
        out=wm.neighbor_outputs(post,nxt,run_eff,mover)
        # Combination avoids cancellation at initialization.
        param=tuple(agent.model._pi.parameters())
        route=torch.autograd.grad((out[0].square().sum(-1)*(new_partner[...,3]>1e-6)).mean(),
                                  (action,)+param,allow_unused=True)
        interaction=dict(prior_action_norm=float(route[0].norm()),
                         actor_parameter_norm=float(torch.cat([z.flatten() for z in route[1:]]).norm()))
    okay=(runner.graph is not None and not runner.disabled and all_finite and distinct and max(errors)<1e-6 and min(direct,multi)>0
          and (interaction is None or min(interaction.values())>0))
    return dict(status="PASS" if okay else "FAIL",cuda_graph=runner.graph is not None,graph_disabled=runner.disabled,
                batch=n,horizon=3,numeric_failures=0 if all_finite else 1,dynamic_replay_input_verified=distinct and max(errors)<1e-6,
                largest_eager_difference=max(errors),checks=errors,real_actor_one_step_gradient_l2=direct,
                real_actor_three_step_gradient_l2=multi,learned_two_step_interaction_jacobian=interaction,
                encoder_and_partner_parameters_gradient_none=True)


def packed_source(saved,replay):
    # Observe original draw indices using a temporary CUDA RNG state.
    # The original sampler then draws the same samples and advances RNG once.
    dev=replay._storage_device
    d0=torch.cuda.get_rng_state(dev)
    starts,choices=replay.sampling_ranges()
    starts=torch.as_tensor(starts,device=dev)
    choices=torch.as_tensor(choices,device=dev)
    shape=(32,replay.cfg.batch_size)
    i=torch.randint(len(starts),shape,device=dev)
    offsets=(torch.rand(shape,device=dev)*choices[i]).long()
    current=starts[i]+offsets
    can_prev=(offsets>0).cpu().numpy()
    absolute=current.cpu().numpy()
    torch.cuda.set_rng_state(d0,dev)
    batch=replay.sample_updates(32)
    source=saved["buffer"]["_storage"]["_storage"]
    prev=(absolute-1)%replay.capacity
    now=absolute%replay.capacity
    cpu=source["obs"][torch.from_numpy(now)].numpy()
    assert torch.equal(batch["obs"][:,0].cpu(),torch.from_numpy(cpu))
    prev_x=source["obs"][torch.from_numpy(prev)].numpy()
    commands=source["action"][torch.from_numpy(now)].numpy()
    h=np.zeros((32,shape[1],31,4),np.float32)
    available=np.zeros((32,shape[1],31),bool)
    for b,j in np.argwhere(can_prev):
        x,y=prev_x[b,j],cpu[b,j]
        p,q=probe.partner(x),probe.partner(y)
        em=matcher.ego_replay(x,commands[b,j])
        for a,c in associations(p,q,em)[0].items():
            h[b,j,c]=steps(p[a],q[c],em)[1]
            available[b,j,c]=True
    return batch,h,available,int(can_prev.sum())


def factorial(agent,saved,models):
    from temporal_ablation import original_gradient,guard_state
    from offline_common import restore_rng
    from spowl_agent import CostReplay
    from replay_mix import UpdateBatches
    sys.path.insert(0,str(STAGE0))
    from gradient_factorial import KEYS,metrics,aggregate
    from stage1_paths import save
    past=read(STAGE0/"results/stage0_gradient_factorial.json")
    replay=CostReplay(agent.cfg)
    replay.restore(saved)
    restore_rng(saved["rng"])
    records,h,has,count=packed_source(saved,replay)
    batches=UpdateBatches(records,replay)
    agent.model.train()
    states=guard_state(agent)
    for model in models.values():
        states += [(p,p._version) for p in model.parameters()]
    result={name:[] for name in models}
    orig_max=0.
    for b in range(32):
        obs,acts,*_=batches.sample()
        spowl=original_gradient(agent,obs,acts,tuple(agent.model._pi.parameters()))
        orig_max=max(orig_max,abs(float(spowl.norm())-past["per_batch"][b]["original_temporal_statistics"]["norms"]["spowl"]))
        x=obs[0].detach()
        hist,available=torch.tensor(h[b],device="cuda"),torch.tensor(has[b],device="cuda")
        for mode,net in models.items():
            g={}
            wm=PartnerRollout(agent.physical,net)
            reference=None
            for key in KEYS:
                trace=[]
                loss=objective(agent,wm,x,hist,available,trace=trace,key=key)
                if reference is None:
                    reference=(loss,trace)
                else:
                    assert torch.equal(loss,reference[0])
                    assert all(torch.equal(row[k],old[k]) for row,old in zip(trace,reference[1],strict=True) for k in row)
                g[key]=all_grads(loss,agent,net).double()
            assert all(torch.isfinite(v).all() for v in g.values())
            result[mode].append(dict(batch=b,**metrics(g,spowl.double())))
        print(f"Frozen factorial batch {b+1}/32",flush=True)
    assert all(p._version==v for p,v in states)
    assert orig_max==0.,orig_max
    return dict(batches=32,observations_per_batch=256,history_available_anchor_frames=count,
                history_available_neighbor_slots=int(has.sum()),spowl_historical_norm_max_difference=orig_max,
                exact_forward_across_factor_groups=True,weights_unchanged=True,
                P0_reference=str(STAGE0/"results/stage0_gradient_factorial.json"),
                models={name:dict(effects=aggregate(rows,"effects"),groups=aggregate(rows,"groups"),
                increments=aggregate(rows,"increments"),pairwise=aggregate(rows,"pairwise"),per_batch=rows)
                for name,rows in result.items()})


def main():
    assert read(RESULTS/"gate1_2_training.json")["status"]=="PASS"
    assert len(sys.argv)==2 and sys.argv[1] in ("graph","factorial")
    saved=open_snapshot()
    _,settings=phys_params()
    from continue_training import construction
    from spowl_agent import initialize
    initialize()
    _,agent=construction(saved,settings,"both",0.,False,compile=False)
    began=perf_counter()
    if sys.argv[1]=="graph":
        agent.model.eval()
        cache=load_cache("train")
        graph={}
        for mode in MODES:
            net=None if mode=="P0" else checkpoint(mode)
            graph[mode]=checked_capture(agent,net,cache)
            print(f"CapturedUpdate {mode}: {graph[mode]['status']}",flush=True)
            save(RESULTS/"gate1_3_graph.json",graph)
    else:
        pick=read(OUT/"configs/Pstar.json")
        repeat=factorial(agent,saved,{m:checkpoint(m) for m in pick["candidates"]}) if pick["candidates"] else None
        save(RESULTS/"gate1_3_factorial.json",dict(results=repeat,elapsed_seconds=perf_counter()-began))


if __name__=="__main__":
    main()
