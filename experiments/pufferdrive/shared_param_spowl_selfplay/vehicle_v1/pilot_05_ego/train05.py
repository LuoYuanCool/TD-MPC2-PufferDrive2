"""R0-LR: retain the M25 collector, D objective and EMA timing, change only Actor Adam LR."""
import json
import subprocess
from unittest.mock import patch
import train04
from runtime05 import ROOT,GROUP,START,Runtime,freeze


def init_check(state):
    record=ROOT/'reports'/f'{GROUP}_330k_init.json'
    if not record.exists():
        subprocess.run(['./run.sh','self05.py','--init-check'],cwd=ROOT,check=True)
    proof=json.loads(record.read_text())
    assert proof['passed'] and proof['action_max_abs']==0 and proof['group']==state.route
    assert proof['verified_keys']==len(state.avg.names) and proof['ema_count']==0


class ExactSteps(train04.ExactSteps):
    def start(self,state,actions,row,data,starts,sampled):
        assert state.route==GROUP and state.planner is not None
        assert row['eligible']==row['primary']['called']

    def updated(self,state,stats):
        super().updated(state,stats)
        if state.updates==self.first or state.updates%2000==0 or state.updates==345000:
            print('LR',state.updates,state.learning_rates(),flush=True)


if __name__=='__main__':
    with patch.multiple(train04,ROOT=ROOT,ORIGIN={GROUP:START},Runtime=Runtime,freeze=freeze,
                        ExactSteps=ExactSteps,init_check=init_check):
        train04.train(GROUP)
