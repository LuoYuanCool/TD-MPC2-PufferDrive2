"""Exercise the evaluation path on two archived maps without producing formal rows."""
from evaluate import ROOT, _rollout, setup, EVAL_SEED, VAL_MAP_IDS_PATH
import json
import csv
import torch
setup('C_v10 short native check')
from C_v9.cv9_model import create_agent
old = ROOT.parent/'C_v9/D'
s = torch.load(old/'checkpoints/step-00250000.pt',map_location='cpu',weights_only=False,mmap=True)
ag,cfg,_=create_agent(s['native_layout'],'D',seed=EVAL_SEED,compile_flag=False)
ag.load(s)
ag.scale.load_state_dict(s['scale'])
ag.model.eval()
assert ag.factor and ag.constrain_p and ag.mode=='fixed_length'
maps=json.loads(VAL_MAP_IDS_PATH.read_text())[:2]
_,rows,records=_rollout(ag,cfg,maps,None,True)
with (old/'evaluations/250000/default_actor_all_vehicles.csv').open() as f:
    orig={(row['scenario_id'],int(row['track_id'])):row for row in csv.DictReader(f) if int(row['map_id']) in maps}
assert len(rows)==len(orig)==len(records)
print('verified native fields',len(rows),sum(r['safe_success'] for r in rows),
      'historical safe labels matching',sum(str(r['safe_success'])==orig[r['scenario_id'],r['track_id']]['safe_success'] for r in rows))
