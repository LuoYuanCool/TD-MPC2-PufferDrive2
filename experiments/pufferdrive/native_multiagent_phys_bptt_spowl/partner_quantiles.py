"""Supplement the frozen calibration with stable and changed neighbor observations."""
import numpy as np
import torch

from experiment_io import OUT, dump, model, physical, read
from differentiate import mean_actor
from calibrate import motion


def groups(before, after, displacement, ended):
    old = before[:,8:225].reshape(-1,31,7).astype(np.float64)
    new = after[:,8:225].reshape(-1,31,7).astype(np.float64)
    valid_old = old[...,3]>1e-6
    valid_new = new[...,3]>1e-6
    slot_change=(valid_old!=valid_new).any(1)
    common=valid_old&valid_new
    dims_change=(common & (np.abs(old[...,2:4]-new[...,2:4])>1e-5).any(-1)).any(1)
    c,s=np.cos(displacement[:,3,None]),np.sin(displacement[:,3,None])
    x,y=new[...,0]*50.,new[...,1]*50.
    real_prev_frame=np.stack((c*x-s*y,s*x+c*y),axis=-1)+displacement[:,None,1:3]
    old_position=old[...,0:2]*50.
    expected_position=old_position+old[...,4:6]*old[...,6,None]*10.
    large_error=(common&(np.linalg.norm(real_prev_frame-expected_position,axis=-1)>1.)).any(1)
    large_displacement=(common&(np.linalg.norm(real_prev_frame-old_position,axis=-1)>1.)).any(1)
    ego_changed=ended|(before[:,6]!=after[:,6])
    return dict(slot_mask_changed=slot_change,slot_dimensions_changed=dims_change,ego_lifecycle=ego_changed,
                neighbor_jump_1m=large_error,raw_displacement_1m=large_displacement)


def quant(values):
    if not len(values):
        return dict(n=0,p50=None,p75=None,p90=None,p95=None,mean=None)
    p=np.percentile(values,[50,75,90,95])
    return dict(n=len(values),p50=float(p[0]),p75=float(p[1]),p90=float(p[2]),p95=float(p[3]),
                mean=float(np.mean(values)))


@torch.no_grad()
def main():
    source=OUT/"results/calibration_states.npz"
    with np.load(source) as f:
        before,after,actions,ordinary,ended=(f[k] for k in ("pre","post","action","ordinary","done"))
        displacement=motion(f["before"],f["moved"])
    parts=groups(before,after,displacement,ended)
    stable=~(parts["slot_mask_changed"]|parts["slot_dimensions_changed"]|parts["ego_lifecycle"]|parts["neighbor_jump_1m"])
    agent,_=model()
    wm=physical(read(OUT/"configs/calibrated_phys_params.json"),agent.device)
    error=np.zeros(len(before),np.float64)
    # Keep the exact original batching for the previously reported ordinary cohort.
    for cohort in (ordinary,~ordinary):
        ix=np.flatnonzero(cohort)
        for ids in np.array_split(ix,max(1,len(ix)//128)):
            x,y,a=(torch.as_tensor(v[ids],device=agent.device) for v in (before,after,actions))
            reconstructed=wm.step(x,a)[0]
            actual=mean_actor(agent,agent.model.encode(y,None))
            predicted=mean_actor(agent,agent.model.encode(reconstructed,None))
            error[ids]=(actual-predicted).norm(dim=-1).cpu().numpy()
    split=dict(all_train_calibration=quant(error),ordinary_original=quant(error[ordinary]),
               stable=quant(error[stable]),slot_or_state_change=quant(error[~stable]),
               ordinary_no_jump=quant(error[ordinary&stable]),ordinary_with_jump=quant(error[ordinary&~stable]))
    assert split["stable"]["n"]+split["slot_or_state_change"]["n"]==len(before)
    path=OUT/"results/stage0_summary.json"
    history=read(path)
    history["neighbor_reconstruction_diagnostics"] = dict(
        radius_cutoff_m=50.,norm_squared_cutoff=2500.,native_rule="distance squared > 2500.0 excludes neighbor",
        physical_rule="valid observed partner and reconstructed distance squared <= 2500.0; vacated slots zeroed",
        parameters_preserved=True,
        split_rule=("Stable requires unchanged occupied-slot mask and slot dimensions, no target lifecycle edge, "
                    "and maximum visible neighbor residual <= 1 m after ego motion and nominal constant-velocity advance. "
                    "Pairing by occupied slot is an observation proxy. The ordinary cohort additionally verifies native "
                    "partner IDs, pre/post road grid, and non-incident status."),
        observed_transitions=len(before),flag_counts={k:int(v.sum()) for k,v in parts.items()},
        action_l2_quantiles=split)
    dump(path,history)
    print(split,flush=True)


if __name__=="__main__":
    main()
