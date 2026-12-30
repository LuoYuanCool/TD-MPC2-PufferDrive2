"""Run in Pilot29's original module context only. Do not import the two PufferDrive bindings together."""
import sys, os, hashlib, csv, json
from pathlib import Path
import torch, numpy as np
B=Path(__file__).resolve().parent
sys.path.insert(0, str(B.parent/'pilot_11'))
import net29, model11
from common_sp import EVAL_SEED,enforce_strict_fp32
from net29 import get_actor
os.chdir(net29.HOME)
torch.set_num_threads(1)
enforce_strict_fp32(EVAL_SEED,label='P29-BehaviorBench')
checkpoint=Path('job/snap/130000.pt')
model, digest=get_actor(130000)
assert digest==json.load(open('job/eval/dev_130000_raw.json'))['sha']
assert digest=='877aed7141d26649f74eb37939255b2f0682ecc6c44c8a6cd7ca676a44fe29ae'
class Deterministic(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.actor=model
    def forward(self,x):
        return torch.tanh(self.actor(x))
pi=Deterministic().eval()
rows=list(csv.DictReader(open('official/dev.csv')))[:8]
env=model11.VehicleEnv(str(Path('maps').absolute()),len(rows),EVAL_SEED,1,
    map_ids=[int(r['map_id']) for r in rows],evaluation=True,condition_mode='default',route='Global')
frames=[]
with torch.no_grad():
    try:
        for t in range(24):
            live=env.active_mask.astype(bool)
            obs=env.actor_observations()
            frames.append(obs[live].copy())
            act=np.zeros((*live.shape,2),np.float32)
            act[live]=pi(torch.from_numpy(obs[live])).numpy()
            env.step_all_agents(act,live.any(axis=1))
    finally:
        env.close()
    x=torch.from_numpy(np.concatenate(frames))
    ts=torch.jit.trace(pi,x[:1],check_trace=True)
    ts.save(str(B/'pilot29_130k.ts'))
    loaded=torch.jit.load(str(B/'pilot29_130k.ts'),map_location='cpu').eval()
    y=pi(x)
    y1=torch.cat([loaded(o[None]) for o in x])
    ref1=torch.cat([pi(o[None]) for o in x])
    assert torch.isfinite(y1).all() and torch.allclose(y1,ref1,atol=1e-6,rtol=1e-6)
    sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
    report=dict(run=net29.RUN,k=130000,state_sha256=digest,checkpoint_sha256=sha(checkpoint),torchscript_sha256=sha(B/'pilot29_130k.ts'),torch=torch.__version__,native_observations=len(y1),max_abs_action_error=(y1-ref1).abs().max().item(),batch_error=(y1-y).abs().max().item(),obs_shape=list(x.shape),condition_example=x[0,-5:].tolist())
    print(report)
    (B/'export_check.json').write_text(json.dumps(report,indent=2))
    np.savez_compressed(B/'storage/cache/native.npz',x=x.numpy(),y=ref1.numpy(),t0=frames[0])
