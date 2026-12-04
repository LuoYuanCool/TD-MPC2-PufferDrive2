"""Trace the calibration sample with the greatest independent Classic risk difference."""
import sys
import numpy as np
import torch
from common_audit import PHYS, RESULTS, dump, read
from pool_regression import independent_step


def main():
    stage=read(RESULTS/"stage0_gradient_factorial.json")
    case=stage["zero_init"]["samples"]["original_calibration"]["float32"]["worst"]["risk"]
    row=case["row"]
    begin=row-row%256
    at=row-begin
    sys.path.insert(0,str(PHYS))
    from experiment_io import physical
    model=physical(read(PHYS/"configs/calibrated_phys_params.json"),"cuda")
    with np.load(PHYS/"results/calibration_states.npz") as f:
        scenario=str(f["scenario_id"][row])
        tick=int(f["tick"][row])
        obs,a,p,h=(torch.tensor(f[k][begin:begin+256],device="cuda")
                   for k in ("pre","action","previous","history"))
    with torch.no_grad():
        original,v0,_=model.step(obs,a)
        classic,v1=independent_step(model,obs,a)
        eo,po,ro=model.split(original)
        ec,pc,rc=model.split(classic)
        hybrid=torch.cat((ec,torch.cat((po[...,:2],pc[...,2:]),-1).flatten(-2),rc.flatten(-2)),-1)
        def risk(state,velocity):
            return model.costs(obs,state,a,p,h,velocity)[1][at].item()
        ref,independent,recovered=risk(original,v0),risk(classic,v1),risk(hybrid,v1)
        pos_diff=(po[at,...,:2]-pc[at,...,:2]).abs()
        result=dict(row=row,scenario_id=scenario,tick=tick,original_geo_risk=ref,classic_geo_risk=independent,
                    swap_only_partner_position_geo_risk=recovered,unexplained_absolute_difference=abs(ref-recovered),
                    partner_position_max_abs=float(pos_diff.max()),changed_slots=int(pos_diff.any(-1).sum()),
                    ego_road_partner_nonposition_and_velocity_equal=all(torch.equal(x[at],y[at]) for x,y in
                         ((eo,ec),(ro,rc),(po[...,2:],pc[...,2:]),(v0,v1))),
                    observed_error_reproduced=ref==case["reference"] and independent==case["classic"])
    dump(RESULTS/"stage0_zero_risk_trace.json",result)
    print(f"Calibration row {row}: swapping only partner positions changes GeoRisk from {independent} to {recovered}, P0 {ref}.",flush=True)


if __name__=="__main__":
    main()
