"""Use the H=3 entropy normalization for the fallback growth check."""
import numpy as np
import torch

from io05 import HERE, PROTOCOL, STEP0, dump, seed_one
from assets import frozen_partner, physical_model, read
from gradients05 import get_input, growth, vector
from objective05 import Objective


if __name__ == "__main__":
    master = seed_one(3)
    objective = Objective(master,frozen_partner(master.device),physical_model(master.device))
    reference = read(HERE/"gradients.json")["scene_rows"]
    with np.load(STEP0/"check01_replay_anchors.npz") as source:
        rows = {k:source[k] for k in ("obs","history","has","previous","has_previous")}
    rows["start_obs"] = rows["obs"][:,0]
    gen = torch.Generator(device=master.device).manual_seed(PROTOCOL["gradient_noise_seed"])
    for _ in range(32):
        torch.randn((6,256,2),generator=gen,device=master.device)
    params=tuple(master.model._pi.parameters())
    scale=master.scale.value.detach().clone().squeeze()
    out=[]
    for row in reference:
        batch=get_input(rows,[row["row"]],master.device)
        eps=torch.randn((6,1,2),generator=gen,device=master.device)[:4]
        sample=dict(scenario=row["scenario"],row=row["row"])
        for arm,detached in (("B",True),("C",False)):
            terms,*_=objective.terms(*batch,3,eps,detached)
            _,channels,_=objective.loss(terms,scale)
            sample[arm]=[float(vector(x,params).norm()) for x in channels[:-1].sum(-1)]
        out.append(sample)
    rng=np.random.default_rng(PROTOCOL["scene_growth_sample_seed"])
    factors={arm:growth(np.array([r[arm] for r in out]),rng) for arm in ("B","C")}
    dump("growth_exact_h3.json",dict(growth=factors,scene_rows=out,rollout_horizon=3))
    print("H3 fallback",factors,flush=True)
