"""Vehicle pilot 03. Separate the T1 import, branch restarts and absolute clocks."""
import json
from pathlib import Path
from time import perf_counter
from types import MethodType
from unittest.mock import patch
import numpy as np
import torch
import train02 as prev
from train02 import base, check_equal, LOGS
from train_marks import OLD_WORLD, CHANGED
from planner02 import Planner, CFG
from objective03 import objectives

ROOT = Path(__file__).resolve().parent
P2 = ROOT.parent / 'pilot_02_mppi'
assert prev.ROOT == P2 and OLD_WORLD == 310000
EXPERIMENT = 'vehicle_v1/pilot_03_actor'
START, END = 310000, 330000
MILESTONES = (315000, 320000, 325000, 330000)
GROUPS = ('R0', 'R1')
PARENT = P2/'T1/checkpoints/resume-00310000.pt'
if not PARENT.is_file():
    PARENT = P2/'T1/checkpoints/resume.pt'
CAL = ROOT/'configs/calibration.json'
FIELDS = ('gradient_updates','readout_updates','vector_steps','total_world_steps',
          'agent_transitions','training_agent_transitions','replay_total_rows',
          'replay_committed_transitions','train_seconds','eval_seconds','wall_seconds',
          'readout_seconds','pid_readings')


def parent_identity():
    st = PARENT.stat()
    return dict(path=str(PARENT), bytes=st.st_size, mtime_ns=st.st_mtime_ns,
                experiment=prev.EXPERIMENT, group='T1', updates=START, seed=1)


def spec_for(group, alpha):
    assert group in GROUPS
    spec = prev.spec_for('T1', START)
    spec.update(experiment=EXPERIMENT, group=group, start_updates=START, route_end=END,
                milestones=list(MILESTONES), initialization='pilot_02_mppi/T1@310000',
                methods={g:'D' for g in GROUPS}, training_order=list(GROUPS),
                formal_new_updates={g: END-START for g in GROUPS}, total_experiment_updates=40000,
                parent=str(PARENT), parent_id=parent_identity(), planner=CFG,
                calibrated_alpha=float(alpha), alpha=float(alpha) if group=='R1' else 0.,
                auxiliary='mean negative P_safe on real valid clean H+1 states' if group=='R1' else 'none',
                evaluation='A_all', inherited_assignment=True, marker_boundary=OLD_WORLD)
    spec['selection']['old_scenes']='resume assigned T1 role until scene_reset'
    assert spec['method']=='D' and spec['collection']=='S' and spec['online_mppi']
    assert spec['entropy_coef']==1e-4 and spec['selection']['probability']==CFG['collect_fraction']==.25
    return spec


def calibration():
    result = json.loads(CAL.read_text())
    assert result['pass'] and result['parent']==parent_identity() and result['valid_batches']>0
    assert 0 < result['alpha'] < float('inf')
    return result


class Runtime(prev.Runtime):
    def __init__(self, stack, group, out, logs, *, calibration_only=False):
        source = out/'checkpoints/resume.pt'
        if calibration_only or not source.exists():
            source = PARENT
        importing = source == PARENT
        alpha = 0. if calibration_only else calibration()['alpha']
        spec = spec_for(group, alpha)
        if importing:
            # The old T1 resume path performs the original spec, Adam, target, RNG
            # and environment checks. test=True prevents touching its logs.
            super().__init__(stack,'T1',START,out,logs,source,test=True)
            self.route,self.end,self.spec = group, END, spec
            self.test,self.fork = calibration_only,True
            saved = torch.load(source, weights_only=False, map_location='cpu', mmap=True)
            assert saved['experiment']==prev.EXPERIMENT and saved['group']=='T1'
            assert saved['spec']==prev.spec_for('T1',START)
            assert saved['vector_steps']==self.vstep==20000 and saved['total_world_steps']==320000
            assert saved['gradient_updates']==saved['readout_updates']==saved['pid_totals']['n']==START
            assert saved['replay_total_rows']==self.rep.total_rows
            check_equal(saved['assignment'],self.col.assignment_state(),'T1.assignment')
            self.initial={k:saved[k] for k in FIELDS}
            self.wall0=self.eval_seconds=self.io_seconds=self.train_seconds=self.planning_seconds=self.downtime=0.
            self.online._seconds=0.
            self.imported.update(fork=True, marker_boundary=OLD_WORLD,
                inherited_changed=int(np.count_nonzero(self.col.ring.mark & CHANGED)),
                occurrence=self.col.occurrence.tolist(), assignment_restored=True)
            if not calibration_only:
                prev.restore_logs(logs,out,None)
                base.atomic_write_json(out/'configs'/f'import-{START:08d}.json',self.imported)
                base.atomic_write_json(out/'configs/resolved.json',dict(**spec,runtime=self.runtime, precision=self.precision))
                base.write_jsonl(logs['optimizer'],dict(step=START,restore=True,groups=self.imported['after'],
                    grad_norm=None,clip_rate=None,relative_update=None))
        else:
            # Only the branch's own offsets are meaningful here.
            with patch.object(prev,'EXPERIMENT',EXPERIMENT), patch.object(prev,'spec_for',return_value=spec):
                super().__init__(stack,group,END,out,logs,source)
            assert not self.fork and self.initial['gradient_updates']==START
        assert self.spec==spec and self.route==group and self.end==END
        assert self.learner.which==(True,True) and self.ag.branch=='I'
        if self.planner is None and self.spec['collection']=='S':
            self.planner=Planner(self.ag,self.online.read)
        assert isinstance(self.planner,Planner) and self.planner.ag is self.ag
        if group=='R1':
            self.learner.alpha03=spec['alpha']
            self.learner.objectives=MethodType(objectives,self.learner)
        self.verify()

    def counts(self):
        c=super().counts()
        c.update(new_updates=self.updates-START, alpha=self.spec['alpha'])
        return c

    def weights(self):
        state=super().weights()
        state.update(experiment=EXPERIMENT, parent_id=self.spec['parent_id'])
        return state
