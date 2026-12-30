import torch,os,json,sys
from pathlib import Path
from worker import hasher
root=Path(__file__).resolve().parent
k=100000
x=torch.load(root/'../pilot_20/D/pilot_01/common/checkpoints/resume-00100000.pt',map_location='cpu',mmap=True,weights_only=False)
st={a:b for a,b in x['model'].items() if a.startswith(('_encoder.','_pi.'))}
prev=root/'bulk/D20/pairs/99000.pt'
assert hasher(*(st[k].numpy() for k in sorted(st)))==json.loads((root/'evidence/baseline.json').read_text())['step_100001']['encoder_actor_sha']
for a in sys.argv[1:]:
 assert a in ('Common',) and not (root/a/'pilot_01/D/checkpoints/resume.pt').exists()
 torch.save(dict(arm=a,k=k,model=st,prev=str(prev),prevsha=json.loads(prev.with_suffix('.json').read_text())['sha']),root/a/'current.pt')
