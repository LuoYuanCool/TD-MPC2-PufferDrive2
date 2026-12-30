"""Evidence for the FP32 guard interruption, read-only except for the small JSON report."""
from pathlib import Path
import json,hashlib
j=Path('job')
def read(name):
    stream=(j/'logs'/(name+'.jsonl')).open()
    old=next((j/'archive').glob(name+'.jsonl.uncommitted.1798612849*'))
    return [json.loads(next(stream)) for i in range(946)][64:],list(map(json.loads,old.open()))
s,b=read('steps');y,c=read('samples')
assert len(s)==len(y)==882 and len(b)==881 and len(c)==882
assert [v['step'] for v in s]==list(range(65,947))
assert s[-1]['check_error']==0. and s[-1]['check_score']<=1
r=dict(run=(j/'run_id').read_text().strip(),recovery=64,attempt_failed=946,limit=2.e-6,former_max_error=2.384185791015625e-6,
    old_actor=(json.loads((j/'archive/precision946/latest.json').read_text())['actor']),excluded=881,
    check_max_after=max(t['check_error'] for t in s),new_step_946=s[-1]['check_score'],
    sample_mismatch=sum(v!=w for v,w in zip(y,c)),
    numerical_mismatch={k:sum(v[k]!=w[k] for v,w in zip(s,b)) for k in ('alpha_E','alpha_H','world_loss','actor_loss','E_move','H_move','F_move','act_change')},
    prior=hashlib.sha256((j/'archive/precision946/loss35.py').read_bytes()).hexdigest(),repair='f9043ad9443bcf320d50e4a1b3a6932dc3fc1b3a843d85ce3d89e6c3568b2aa4')
(j/'proof/recovery_946.json').write_text(json.dumps(r,indent=2))
print(r)
