"""Read-only check of reproduction. Always outside the learner and never feeds it."""
from pathlib import Path
import json
import torch

root = Path(__file__).resolve().parent
torch.set_num_threads(1)

def compare(file, ref, key):
    def load(path):
        return torch.load(path, mmap=True, map_location='cpu', weights_only=False)[key]
    a,b=load(file),load(ref)
    assert a.keys()==b.keys()
    rows={}
    for k,v in a.items():
        if not isinstance(v,torch.Tensor):continue
        rows[k]=0. if torch.equal(v,b[k]) else float((v.double()-b[k].double()).abs().max())
    policy=[k for k in rows if k.startswith(('_pi.','_encoder.'))]
    assert policy
    return dict(tensors=len(rows),exact=sum(v==0 for v in rows.values()),
                policy=len(policy),policy_exact=sum(rows[k]==0 for k in policy),
                max_abs=max(rows.values()),max_policy_abs=max(rows[k] for k in policy))

def recorded(path):
    return {d['gradient_updates']:d for d in map(json.loads,path.read_text().splitlines())}

out={}
for folder,step in (('pilot_01/common',100000),('pilot_01/D',300000),
           ('pilot_02_mppi/T1',310000),('pilot_03_actor/R0',330000),('pilot_05_ego/R0-LR',350000)):
    if not (root/folder/'logs/complete.json').exists():continue
    weight='inference-ema' if step==350000 else 'step'
    file=Path(folder)/'checkpoints'/f'{weight}-{step:08d}.pt'
    if not (root/file).exists():continue
    path=Path(folder)/'logs/training.jsonl'
    x,y=recorded(root/path),recorded(root.parent/path)
    common=sorted(x.keys() & y.keys())
    fields=['metrics','grad_diag','replay_total_rows','empirical']
    rec=dict(our_logs=len(x),old_logs=len(y),joint=len(common),
             equal={name:sum(x[t][name]==y[t][name] for t in common) for name in fields})
    rec.update(compare(root/file,root.parent/file,'model'))
    out[folder]=rec
    print(folder,rec)
if (root/'correction/warm.pt').is_file():
    out['warm']=compare(root/'correction/warm.pt',root.parent/'pilot_09_policy_keep/warm/actor.pt','head')
    print('warm',out['warm'])
(root/'logs/reproduction.json').write_text(json.dumps(out,indent=2))
