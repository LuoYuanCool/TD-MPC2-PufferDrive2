"""Fourth round only. Each route owns a different ancestor, Replay and assignment."""
from pathlib import Path
import json
from unittest.mock import patch
import numpy as np
import torch
import train02 as prev
from train02 import base, check_equal, LOGS
from planner02 import Planner, CFG
from train_marks import OLD_WORLD, CHANGED
from C_v11.imagination import Learner as ObjectiveD
from C_v12.learner import Learner
from ema04 import Average, EXPERIMENT, START, HALF, BETA

ROOT = Path(__file__).resolve().parent
P2 = ROOT.parent/'pilot_02_mppi'
P3 = ROOT.parent/'pilot_03_actor'
GROUPS = ('M25','A0')
ORIGIN = {'M25':330000,'A0':310000}
OLD = {'M25':(P3,'R0'),'A0':(P2,'T0')}
END=350000
NODES=(340000,345000,350000)
FULL=(330000,340000,350000)
assert prev.ROOT==P2 and OLD_WORLD==310000
FIELDS = ('gradient_updates','readout_updates','vector_steps','total_world_steps',
          'agent_transitions','training_agent_transitions','replay_total_rows',
          'replay_committed_transitions','train_seconds','eval_seconds','wall_seconds',
          'readout_seconds','pid_readings')


def parent(group):
    root,old = OLD[group]
    path=root/old/'checkpoints'/f'resume-{ORIGIN[group]:08d}.pt'
    if not path.exists():
        path=path.with_name('resume.pt')
    st=path.stat()
    return dict(path=str(path),experiment=f'vehicle_v1/{root.name}',group=old,
                updates=ORIGIN[group],mtime_ns=st.st_mtime_ns,bytes=st.st_size)


def original(group):
    if group=='A0':
        return prev.spec_for('T0',310000)
    import runtime03
    assert runtime03.ROOT==P3
    return runtime03.spec_for('R0',runtime03.calibration()['alpha'])


def spec_for(group):
    assert group in GROUPS
    s=prev.spec_for('T1' if group=='M25' else 'T0',330000)
    p=parent(group)
    s.update(group=group,experiment=EXPERIMENT,initialization=p['experiment']+'/'+p['group'],
             parent=p['path'],parent_id=p,methods={g:'D' for g in GROUPS},training_order=list(GROUPS),
             start_updates=ORIGIN[group],route_end=END,formal_new_updates={g:END-ORIGIN[g] for g in GROUPS},
             total_experiment_updates=60000,alpha=0.,auxiliary='none',marker_boundary=OLD_WORLD,
             milestones=[k for k in FULL if k>ORIGIN[group]],evaluation_steps=[k for k in (START,*NODES) if k>ORIGIN[group]],
             planner=CFG if group=='M25' else None, evaluation='A_all',inherited_assignment=True,
             ema=dict(start=START,half_life=HALF,beta=BETA,modules=['_encoder.state','_pi'],
                      dtype='float32',use='evaluation only',update='after each completed actor update'))
    s['selection']['old_scenes']='restore per-slot selection until next scene_reset'
    assert s['method']=='D' and s['collection']==('S' if group=='M25' else 'stochastic_actor')
    assert s['entropy_coef']==1e-4 and s['selection']['probability']==CFG['collect_fraction']==.25
    assert s['recent_replay_fraction']==.5 and s['batch_size']==256
    return s


def freeze():
    path=ROOT/'configs/experiment.json'
    data=dict(experiment=EXPERIMENT,groups={g:spec_for(g) for g in GROUPS},total_formal_updates=60000,
              eval_seed=20261119,eval_nodes=list(NODES),eval_raw=21,eval_ema=18,bootstrap_draws=20000,
              primary=['M25_raw-A0_raw','M25_ema-M25_raw'],cohorts=['fixed','independent','fresh'],
              criterion=dict(success_strictly_above=4138,max_incident=268,max_first_off=91,min_long_success=834,
                             tiebreak=['A0','raw'],fallback='R0',step=END,target_92=4151))
    if path.exists():
        assert json.loads(path.read_text())==data
    else:
        base.atomic_write_json(path,data)


class Runtime(prev.Runtime):
    def __init__(self,stack,group,out,logs):
        spec=spec_for(group)
        src=out/'checkpoints/resume.pt'
        importing=not src.is_file()
        p=spec['parent_id']
        if importing:
            src=Path(p['path'])
        old_group=p['group'] if importing else group
        old_spec=original(group) if importing else spec
        exp=p['experiment'] if importing else EXPERIMENT
        # Same audited restore code used by T0 and R0. Only our own restart may touch log offsets.
        with patch.object(prev,'EXPERIMENT',exp), patch.object(prev,'spec_for',return_value=old_spec):
            super().__init__(stack,old_group,ORIGIN[group] if importing else END,out,logs,src,test=importing)
        saved=torch.load(src,map_location='cpu',mmap=True,weights_only=False)
        assert (saved['experiment'],saved['group'],saved['spec'])==(exp,old_group,old_spec)
        assert self.updates==saved['readout_updates']==saved['pid_totals']['n']==saved['gradient_updates']
        assert saved['total_world_steps']==self.vstep*16==self.updates+10000
        assert saved['vector_steps']==self.vstep and self.rep.total_rows==saved['replay_total_rows']
        check_equal(saved['assignment'],self.col.assignment_state(),'assignment')
        if importing:
            assert self.updates==ORIGIN[group] and self.vstep==(21250 if group=='M25' else 20000)
            self.initial={k:saved[k] for k in FIELDS}
            self.route,self.end,self.spec=group,END,spec
            self.test,self.fork=False,True
            self.wall0=self.eval_seconds=self.io_seconds=self.train_seconds=self.planning_seconds=self.downtime=0.
            self.online._seconds=0.
            prev.restore_logs(logs,out,None)
            base.write_jsonl(logs['optimizer'],dict(step=self.updates,restore=True,groups=self.imported['after'],
                                                   grad_norm=None,clip_rate=None,relative_update=None))
        else:
            assert not self.fork and self.initial['gradient_updates']==ORIGIN[group]
            assert saved['new_updates']==self.updates-ORIGIN[group]
        assert self.route==group and self.spec==spec and self.end==END and not self.test
        assert isinstance(self.learner,Learner) and self.learner.update.__func__ is Learner.update
        assert self.learner.objectives.__func__ is ObjectiveD.objectives and 'objectives' not in vars(self.learner)
        assert self.learner.which==(True,True) and self.ag.branch=='I' and not hasattr(self.learner,'alpha03')
        assert self.ag.cfg.entropy_coef==1e-4
        self.planner=Planner(self.ag,self.online.read) if spec['collection']=='S' else None
        assert (self.planner is not None)==spec['online_mppi']==(group=='M25')
        if self.planner:
            assert self.planner.ag is self.ag
        self.avg=Average(self,None if importing else saved['ema'])
        self.imported.update(fork=importing,group=group,marker_boundary=OLD_WORLD,assignment_restored=True,
             inherited_changed=int(np.count_nonzero(self.col.ring.mark & CHANGED)),
             occurrence=self.col.occurrence.tolist(),selection=self.col.selected.tolist(),planner=bool(self.planner),
             objectives=self.learner.objectives.__module__+'.'+self.learner.objectives.__qualname__,
             world_steps=self.vstep*16,vector_steps=self.vstep,ema_count=self.avg.count,
             ema_modules=self.avg.modules)
        if importing:
            base.atomic_write_json(out/'configs/resolved.json',dict(**spec,runtime=self.runtime,precision=self.precision))
        base.atomic_write_json(out/'configs'/f'import-{self.updates:08d}.json',self.imported)
        check_equal(saved['rng'],base.rng_state(),'after_ema_rng')
        self.verify()
        if importing and self.updates==START:
            self.avg.save(self)

    def counts(self):
        self.avg.flush()
        c=super().counts()
        c.update(new_updates=self.updates-ORIGIN[self.route],ema_count=self.avg.count,
                 ema_seconds=self.avg.seconds,ema_io_seconds=self.avg.io_seconds)
        return c

    def weights(self):
        value=super().weights()
        value.update(experiment=EXPERIMENT,parent_id=self.spec['parent_id'],variant='raw')
        return value

    def full(self):
        assert self.avg.step==self.updates and self.avg.count==max(0,self.updates-START)
        return dict(**super().full(),ema=self.avg.pack())
