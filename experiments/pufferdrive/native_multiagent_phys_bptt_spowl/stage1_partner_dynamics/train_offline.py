"""Fit only the four small Stage 1 neighbor nets using frozen matched sequences."""
from collections import defaultdict
import time
import numpy as np
import torch
import torch.nn.functional as F
from stage1_paths import OUT,RESULTS,MODES,read,save,phys_params
from partner_net import PartnerDynamicsNet,trajectory_dropout
from prepare_data import load_cache
from association import MATCH,matcher,probe,associations,steps
from graybox import rotated


def parameters(mode):
    data=read(OUT/"configs/frozen_residual_bounds.json")
    return PartnerDynamicsNet(data["tau_move"],data["r_max"],data["psi_max"],mode)


def to_batch(cache,ind,device):
    return {key:torch.tensor(values[ind],device=device) for key,values in cache.items()}


def ratio(a,b):
    return dict(count=int(a),eligible=int(b),fraction=float(a/b) if b else None)


def shape_and_id_test(model,phys):
    ids=torch.tensor([[3418701,993,44723091,6051],[119,362,-1,5069]],device="cuda")
    seed=torch.tensor([[991],[1770]],device="cuda")
    perm=torch.tensor([2,0,3,1],device="cuda")
    d=trajectory_dropout(ids,seed,.15)
    assert torch.equal(trajectory_dropout(ids[:,perm],seed,.15),d[:,perm])
    assert torch.equal(trajectory_dropout(ids[:,perm][:,perm],seed,.15),d[:,perm][:,perm])
    n=65536
    samples=torch.arange(n,device="cuda").reshape(-1,1)
    rates={}
    for m,r in MODES.items():
        if r is None:continue
        marks=trajectory_dropout(samples,torch.full_like(samples,20261202),r)
        rates[m]=float(marks.float().mean())
        if r not in (0.,1.):
            assert abs(rates[m]-r)<.01
    return dict(id_permutation_consistency=True,observed_dropout_fraction=rates)


def calibration_context(opened=192):
    iterator=probe.probe_data()
    next(iterator)
    x,a,history,has,k=[],[],[],[],[]
    cal=set(MATCH["calibration_scenarios"])
    for row,d in iterator:
        if row["scenario_id"] not in cal:continue
        pp=probe.partner(d["obs"])
        valid=probe.valid_steps(d)
        for t in np.flatnonzero(valid):
            if not t or not valid[t-1]:continue
            h=np.zeros((31,4),np.float32)
            ok=np.zeros(31,bool)
            m=matcher.ego_truth(d["world"][t-1,0],d["world"][t,0])
            for b,c in associations(pp[t-1],pp[t],m)[0].items():
                h[c]=steps(pp[t-1,b],pp[t,c],m)[1]
                ok[c]=True
            current=probe.worlds(d,t)
            next_state=probe.worlds(d,t+1)
            moving=np.zeros(31,bool)
            for i,j in probe.seen(d,t).items():
                p,q=current[i],next_state.get(i)
                moving[j]=probe.group(p)=="expert_static" and q is not None and q[4] and np.linalg.norm(p[9:11]-q[9:11])>.01
            x.append(d["obs"][t]);a.append(d["action"][t]);history.append(h);has.append(ok);k.append(moving)
            if len(x)>=opened:
                return [torch.as_tensor(np.stack(v),device="cuda") for v in (x,a,history,has,k)]
    raise ValueError("Calibration cohort was too small")


@torch.no_grad()
def branch_checks(model,phys):
    x,a,h,has,expert=calibration_context()
    _,p,_=phys.split(x)
    # First force only the Classic branch, compare full observation and costs.
    past,eff,mover=model.initial(x,h,has,torch.zeros_like(has))
    false=torch.zeros_like(mover)
    classic,v1,_,_=model.advance(phys,x,a,past,eff,false)
    ref,v0,t=phys.step(x,a)
    diff=(classic-ref).abs().amax().item()
    no_history=torch.zeros_like(x[:,0],dtype=torch.bool)
    out1=phys.costs(x,classic,a,torch.zeros_like(a),no_history,v1,with_comfort=True)
    out0=phys.costs(x,ref,a,torch.zeros_like(a),no_history,v0,with_comfort=True)
    costdiff=max(float((u-v).abs().max()) for u,v in zip(out1,out0,strict=True))
    full,_,_,parts=model.advance(phys,x,a,past,eff,mover)
    _,fullp,_=phys.split(full)
    _,refp,_=phys.split(ref)
    # Independent analytic reference for the moving branch, via a direct
    # rotation by neighbor yaw then old ego transform.
    hxy=p[...,4:6]
    vx,vy=past[...,:2].unbind(-1)
    cos,sin=hxy.unbind(-1)
    move=torch.stack((vx*cos-vy*sin,vx*sin+vy*cos),-1)
    relative=rotated(p[...,:2]*50.+move-t[:,None,1:3],t[:,None,3])
    headed=rotated(rotated(hxy,-past[...,2]),t[:,None,3])
    expected=torch.cat((relative*.02,p[...,2:4],headed,torch.zeros_like(p[...,6:])),dim=-1)
    expected=torch.where((relative.square().sum(-1)<=2500.).unsqueeze(-1),expected,0.)
    movdiff=float((expected-fullp).abs()[mover].max())
    delta=(fullp-refp).norm(dim=-1)
    other_max=float(delta[~mover].max())
    slices={}
    for key,mask in dict(moving_expert=expert,other=~expert,non_mover=~mover,mover=mover).items():
        slices[key]=probe.quant(delta[mask&(p[...,3]>1e-6)].cpu().numpy())
    assert int(mover.sum())>0
    assert max(diff,costdiff,movdiff,other_max)<1e-6,(diff,costdiff,movdiff,other_max)
    return dict(status="PASS",source="60-map calibration partition only (192 frames)",classic_max_obs=diff,
                classic_max_cost=costdiff,mover_zero_residual_max_obs=movdiff,
                unchanged_non_mover_max=other_max,full_zero_heads_vs_P0=slices,**shape_and_id_test(model,phys))


def loss_sum(x,mask):
    return (x*mask).sum()/mask.sum().clamp_min(1)


def supervised(net,phys,d,P,seed):
    x=d["obs"][:,0]
    id0=d["track"][:,0]
    drop=trajectory_dropout(id0,seed,net.rate)
    history,h_eff,mover=net.initial(x,d["history"],d["has"],drop)
    disabled=torch.zeros_like(drop)
    design=P["loss_weights"]
    loss_steps,meas=[],[]
    for k in range(3):
        target=d["target"][:,k]
        base=d["match"][:,k]&d["valid"][:,k,None]
        dv=d["delta"][:,k,:,3]
        disp=d["delta"][:,k,:,:2]
        yaw=d["delta"][:,k,:,2]
        pass_speed=base & (dv.abs()<=P["speed_gate_mps"])
        pass_pos=pass_speed & (disp.norm(dim=-1)<=P["position_gate_m"]) & (
            (disp-d["prior"][:,k]).norm(dim=-1)<=P["position_prior_residual_gate_m"])
        final=pass_pos & (yaw.abs()<=P["heading_gate_rad"])
        oldspeed=d["old_speed"][:,k]
        speed_floor=P["classic_heading_speed_floor_mps"]
        disabled=disabled | (base&(~h_eff)&(oldspeed.abs()<P["zero_speed_eps_mps"])&(disp.norm(dim=-1)>net.tau))
        posvalid=final&~disabled
        angular=posvalid&(mover | (target[...,6].abs()*100.>=speed_floor))
        vmask=final&~mover
        post,_,new_history,parts=net.advance(phys,x,d["act"][:,k],history,h_eff,mover)
        _,pr,_=phys.split(post)
        dist=F.smooth_l1_loss(pr[...,:2]*50.,target[...,:2]*50.,reduction="none",
                             beta=P["position_huber_beta_m"]).sum(-1)
        head=.5*(pr[...,4:6]-target[...,4:6]).square().sum(-1)
        speed=F.smooth_l1_loss(pr[...,6]*100.,target[...,6]*100.,reduction="none",beta=P["speed_huber_beta_mps"])
        ctrl,res_pos,res_yaw=parts[3:]
        l2=torch.where(mover,res_pos.square().sum(-1)+res_yaw.square(),ctrl.square().sum(-1))
        p_loss,h_loss,s_loss,r_loss=(loss_sum(z,w) for z,w in ((dist,posvalid),(head,angular),(speed,vmask),(l2,final)))
        loss=design["position"]*p_loss+design["heading"]*h_loss+design["speed"]*s_loss+design["control_residual_l2"]*r_loss
        loss_steps.append(loss)
        m=final&mover
        counts=torch.stack(tuple(torch.as_tensor(z,device=x.device,dtype=x.dtype) for z in (
            base.sum(),pass_speed.sum(),pass_pos.sum(),final.sum(),(final&disabled).sum(),
            posvalid.sum(), angular.sum(), (posvalid&~mover&(target[...,6].abs()*100.<speed_floor)).sum(),
            (posvalid&mover).sum(),vmask.sum(),m.sum(),
            (m&(res_pos.abs().amax(-1)>=.95)).sum(),(m&(res_yaw.abs()>=.95)).sum(),
            (drop&(id0>=0)).sum(),(id0>=0).sum(),
            p_loss.detach(),h_loss.detach(),s_loss.detach(),r_loss.detach())))
        meas.append(counts)
        x=post
        # The AR history is a new prediction in the current body frame;
        # the original dropout decision and mover branch remain fixed.
        h_eff=((pr[...,3]>1e-6)&~drop) if net.use_history else torch.zeros_like(drop)
        history=torch.where(h_eff.unsqueeze(-1),new_history,0.)
    obj=loss_steps[0]*design["step1"]+(loss_steps[1]+loss_steps[2])*.5*design["steps2_3_mean"]
    return obj,torch.stack(meas)


COLUMNS=("chain","speed","position","jumps_final","unidentifiable","position_targets","heading_targets",
         "classic_low_speed_heading_removed","mover_heading_targets","speed_targets","mover_targets",
         "saturated_position","saturated_yaw","dropped_trajectories","anchor_tracks",
         "position_loss","heading_loss","speed_loss","regularizer")


def summary(m,steps):
    result={}
    for k,a in enumerate(m):
        p={key:int(value) if j<15 else float(value/steps)
           for j,(key,value) in enumerate(zip(COLUMNS,a,strict=True))}
        p.update(speed_filtered=ratio(p["chain"]-p["speed"],p["chain"]),
                 position_filtered=ratio(p["speed"]-p["position"],p["speed"]),
                 heading_jump_filtered=ratio(p["position"]-p["jumps_final"],p["position"]),
                 unidentifiable_filtered=ratio(p["unidentifiable"],p["jumps_final"]),
                 classic_low_speed_filtered=ratio(p["classic_low_speed_heading_removed"],
                    p["position_targets"]-p["mover_heading_targets"]),
                 position_saturation=ratio(p["saturated_position"],p["mover_targets"]),
                 yaw_saturation=ratio(p["saturated_yaw"],p["mover_targets"]),
                 actual_dropout=ratio(p["dropped_trajectories"],p["anchor_tracks"]))
        result[str(k+1)]=p
    return result


def fit(mode,phys,cache,protocol):
    began=time.perf_counter()
    torch.manual_seed(protocol["initialization_seed"])
    net=parameters(mode).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=protocol["learning_rate"],weight_decay=0.)
    rng=np.random.default_rng(protocol["sampling_seed"]+42)
    dr=torch.Generator(device="cuda").manual_seed(protocol["sampling_seed"]+73)
    size=len(cache["obs"])
    batch=protocol["batch_size"]
    assert size%batch==0
    reports=[]
    for epoch in range(protocol["epochs"]):
        order=rng.permutation(size)
        measurements=torch.zeros((3,len(COLUMNS)),device="cuda",dtype=torch.float64)
        total=torch.zeros((),device="cuda")
        steps=size//batch
        for group in order.reshape(-1,batch):
            d=to_batch(cache,group,"cuda")
            drop_seed=torch.randint(0,2**31,(batch,1),device="cuda",generator=dr)
            opt.zero_grad(set_to_none=True)
            loss,counts=supervised(net,phys,d,protocol,drop_seed)
            loss.backward()
            opt.step()
            measurements+=counts
            total+=loss.detach()
        objective=total.item()/steps
        assert np.isfinite(objective) and all(torch.isfinite(p).all() for p in net.parameters()),(mode,epoch,objective)
        reports.append(dict(epoch=epoch+1,optimization_steps=(epoch+1)*steps,loss=objective,
                            hours=(time.perf_counter()-began)/3600,
                            mask_and_saturation_by_horizon=summary(measurements.cpu().numpy(),steps)))
        print(f"{mode} epoch {epoch+1}/{protocol['epochs']} loss={objective:.6f} time={time.perf_counter()-began:.1f}s",flush=True)
    dest=OUT/"checkpoints"/f"{mode}.pt"
    torch.save(dict(mode=mode,model=net.state_dict(),seed=protocol["initialization_seed"],
                    steps=reports[-1]["optimization_steps"]),dest.with_suffix(".tmp"))
    dest.with_suffix(".tmp").replace(dest)
    return dict(checkpoint=str(dest),runs=reports,elapsed_seconds=time.perf_counter()-began,
                trainable_parameters=sum(p.numel() for p in net.parameters()))


def main():
    assert read(RESULTS/"gate1_1_audit.json")["status"]=="PASS"
    metadata=read(RESULTS/"gate1_2_dataset.json")
    protocol=read(OUT/"configs/protocol.json")
    io,params=phys_params()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    wm=io.physical(params,"cuda")
    net=parameters("P1_h1_drop0").cuda()
    preflight=branch_checks(net,wm)
    result=dict(status="IN_PROGRESS",preflight=preflight,dataset=metadata,protocol=protocol,models={"P0":{"trained":False}})
    save(RESULTS/"gate1_2_training.json",result)
    print("Zero-head branches and Hungarian-identity dropout checks passed.",flush=True)
    cache=load_cache("train")
    for m in MODES:
        if MODES[m] is not None:
            result["models"][m]=fit(m,wm,cache,protocol)
            save(RESULTS/"gate1_2_training.json",result)
    result["status"]="PASS"
    save(RESULTS/"gate1_2_training.json",result)


if __name__=="__main__":
    main()
