import os, json
from pathlib import Path
import numpy as np, torch
from pilot29_planner import policy,pack,initial_base
torch.set_num_threads(1)
def as_bench(x):
    pert=np.arange(31,dtype=np.float32)
    nbr=np.column_stack((x[8:225].reshape(31,7),pert)).ravel()
    return np.concatenate((x[:7],nbr,x[225:1121])).astype(np.float32)
d=np.load(Path(os.environ['A'])/'cache/native.npz')
x=d['x']
y=d['y']
with torch.inference_mode():
    seq=[as_bench(a) for a in x]
    rec=np.stack([pack(z,round(90*(1-float(a[-2]))),a[-1]) for z,a in zip(seq,x)])
    rec_c=np.stack([pack(np.r_[z,np.arange(10,dtype=np.float32)],round(90*(1-float(a[-2]))),a[-1]) for z,a in zip(seq,x)])
    assert np.array_equal(rec,x) and np.array_equal(rec_c,x)
    err=max(abs(float(a[-1])-initial_base(as_bench(a))) for a in d['t0'])
    pi=policy()
    act=np.stack([pi(torch.from_numpy(t).unsqueeze(0))[0].numpy() for t in rec])
    out=dict(samples=len(x),roundtrip_1151=True,roundtrip_1161=True,initial_base_error=err,max_action_error=float(abs(act-y).max()))
    print(out)
    assert err<1e-6 and out['max_action_error']<1e-6
    (Path(os.environ['B'])/'adapter_check.json').write_text(json.dumps(out,indent=2))
