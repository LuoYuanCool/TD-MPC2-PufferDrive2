"""Attribute action reconstruction error by substituting the already observed partner block."""
import numpy as np
import torch

from experiment_io import OUT, dump, model, physical, read
from differentiate import mean_actor


@torch.no_grad()
def main():
    agent,_=model()
    wm=physical(read(OUT/"configs/calibrated_phys_params.json"),agent.device)
    with np.load(OUT/"results/calibration_states.npz") as file:
        eligible=np.flatnonzero(file["ordinary"])
        before=file["pre"][eligible]
        after=file["post"][eligible]
        actions=file["action"][eligible]
    residuals={name:[] for name in ("phys","real_partner_only","real_ego_only")}
    for ids in np.array_split(np.arange(len(before)),max(1,len(before)//128)):
        now,truth,a=(torch.as_tensor(x[ids],device=agent.device) for x in (before,after,actions))
        predicted=wm.step(now,a)[0]
        real_a=mean_actor(agent,agent.model.encode(truth,None))
        p=predicted.clone()
        p[:,8:225]=truth[:,8:225]
        e=predicted.clone()
        e[:,:8]=truth[:,:8]
        for k,x in (("phys",predicted),("real_partner_only",p),("real_ego_only",e)):
            ap=mean_actor(agent,agent.model.encode(x,None))
            residuals[k].extend((ap-real_a).norm(dim=1).cpu().tolist())
    metrics={k:dict(mean=float(np.mean(v)),median=float(np.median(v)),p95=float(np.percentile(v,95)),
                    max=float(np.max(v))) for k,v in residuals.items()}
    dump(OUT/"results/reconstruction_decomposition.json",metrics)
    print(metrics,flush=True)


if __name__=="__main__":
    main()
