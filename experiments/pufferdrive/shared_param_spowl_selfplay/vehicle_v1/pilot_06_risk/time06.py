"""G2 post-training measurement. Reuse the same SDC rollout and raw safety head."""
import csv
from unittest.mock import patch

import numpy as np
import torch
from eval06 import ROOT, STEP, runtime, load

old = runtime()
agent, cfg, _ = load(ROOT/'G2/checkpoints/step-00370000.pt','G2','raw',STEP)
from objectives06 import hidden
aux = torch.load(ROOT/'G2/checkpoints/resume-00370000.pt', mmap=True,
                 map_location='cpu',weights_only=False)['extra06']
print('auxiliary updates',aux['updates'])
w, b = (aux[k].to(agent.device) for k in ('weight','bias'))
policy = old.policy_actions
anchors = []

def capture(agent,obs,deterministic):
    action = policy(agent,obs,deterministic)
    if round(90*(1-float(obs[0,-2]))) % 20 == 0:
        anchors.append((obs.copy(),action.copy()))
    return action

@torch.no_grad()
def forecast():
    obs,act = (torch.as_tensor(np.concatenate(x),device=agent.device) for x in zip(*anchors))
    z = agent.model.encode(obs,None)
    h = hidden(agent.model.cost_values,torch.cat((z,act),1))
    logits = (h.bmm(w)+b).unflatten(-1,(2,4))
    remaining = (90*obs[:,-2]).round()
    lower = remaining.new_tensor([1,4,11,21])
    masked = logits.masked_fill(remaining[:,None,None]<lower,-torch.inf)
    q = masked.flatten(-2).softmax(-1).view_as(logits).mean(0).sum(1).cumsum(1)
    p = agent.predictions(z,act,'cost_values')[...,0].sigmoid().mean(0)
    return torch.cat((p[:,None],q[:,:3]),1).cpu().numpy()

root = ROOT/'G2/eval/raw'
with (root/'risk.csv').open() as f:
    ref = list(csv.DictReader(f))
rows = []
for c in old.SETS:
    anchors.clear()
    with patch.object(old,'policy_actions',capture):
        batch,frames,_ = old.collect(agent,cfg,c)
    idx = np.flatnonzero(frames['tick']%20==0)
    idx = idx[np.argsort(frames['call_idx'][idx],kind='stable')]
    for i,(p,q3,q10,q20) in zip(idx,forecast(),strict=True):
        r = batch[int(frames['vehicle_idx'][i])]
        t,first = int(frames['tick'][i]),int(r['first_incident_tick'])
        if r['starts_inside_goal_radius'] or 0 <= first < t:
            continue
        row = ref[len(rows)]
        assert (int(row['map_id']),int(row['tick']),int(row['until_first'])) == (int(r['map_id']),t,first-t+1 if first>=0 else 0)
        row.update(q3=q3,q10=q10,q20=q20)
        rows.append(row)
        assert abs(float(row['P'])-p)<1e-5
    print(c, len(rows))
assert len(rows)==len(ref)
with (root/'time.csv').open('w',newline='') as f:
    writer = csv.DictWriter(f,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
