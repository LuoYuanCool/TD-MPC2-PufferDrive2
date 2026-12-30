"""Isolated read-only recovery probe of the first immutable full checkpoint."""
import wire30 as w
from net30 import *
from unittest.mock import patch
import sys
real_read=Path.read_text
def fixed(path,*args,**kw):
    if path==J/'ck/latest.json':path=J/'ck/full_1.json'
    return real_read(path,*args,**kw)
if __name__=='__main__':
    guard()
    assert sys.argv[1:]==['resume']
    with patch.object(Path,'read_text',fixed),patch.object(w,'lock',lambda _:lock('readonly_reload')):
        w.preflight()
    probe=json.loads((J/'proof/reload_next_2.json').read_text())
    actual=json.loads((J/'proof/step_2.json').read_text())
    keys=['world_loss','actor_loss','Bpi_step','action_move','risk','BF_step','main_reward_loss']
    differences={k:abs(probe['row'][k]-actual[k]) for k in keys}
    assert max(differences.values())<1.e-6,differences
    atom(J/'proof/read_only_recovery.json',dict(step=1,next=2,match=True,differences=differences,run=RUN),True)
    print('PASS NEXT SIGNATURE, STATE AND METRICS',differences)
