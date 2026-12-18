"""One private R0 continuation, using Pilot 04 for collection, EMA and exact milestones."""
import json
import math
from pathlib import Path
from unittest.mock import patch

import torch
import runtime04 as prior
from runtime04 import base, prev, check_equal, START, END, OLD_WORLD, FIELDS
import train_optim
from policy05 import ROOT, GROUP, EXPERIMENT, path_for

ACTOR_LR=1e-4
COHORTS=('fixed','independent','fresh')
original_digest=train_optim.digest


def spec_for():
    spec=prior.spec_for('M25')
    spec.update(experiment=EXPERIMENT,group=GROUP,training_order=[GROUP],methods={GROUP:'D'},
                formal_new_updates={GROUP:END-START},total_experiment_updates=END-START,
                actor_lr=ACTOR_LR,actor_lr_parent=3e-4,primary='outside SDC safe arrival at 350K',
                evaluation='WOMD replay SDC and 350K pure Actor all-vehicle')
    assert spec['collection']=='S' and spec['online_mppi'] and spec['imagine_h']==3
    assert spec['reward_bptt'] and spec['risk_bptt'] and not spec['event_depth_supervision']
    assert spec['alpha']==0 and spec['route']=='Global' and spec['entropy_coef']==1e-4
    return spec


def freeze():
    manifests=ROOT.parent/'manifests'
    def scene_ids(name):
        return {s['scenario_id'] for s in json.loads((manifests/(name+'.json')).read_text())['scenes']}
    train=scene_ids('train')
    overlaps={c:len(train & scene_ids(c)) for c in COHORTS}
    assert len(train)==10000 and not any(overlaps.values()),overlaps
    config=dict(experiment=EXPERIMENT,groups={GROUP:spec_for()},training_overlaps=overlaps,
                training_environment='vehicle_v1',total_formal_updates=END-START,
                sdc_replay_evaluations=21,all_vehicle_evaluations=6)
    path=ROOT/'configs/train05.json'
    if path.exists():
        assert json.loads(path.read_text())==config
    else:
        base.atomic_write_json(path,config)
    for cohort in COHORTS:
        baseline=ROOT/'eval/ego/330000'/cohort/'raw/summary.json'
        if not baseline.is_file():
            raise RuntimeError(f'Complete the R0 WOMD replay first: {baseline}')
        result=json.loads(baseline.read_text())
        who=result['identity']
        assert result['n']==256 and result['actor_updates']==START
        assert (who['cohort'],who['weight'],who['step'],who['variant'])==(
            cohort,str(path_for(START)),START,'raw')


def digest(adam,updates,offline):
    """Use the inherited checks on non-Actor groups. Require the new LR for the Actor."""
    rows=original_digest({k:v for k,v in adam.items() if k!='actor'},updates,offline)
    opt=adam['actor']
    assert len(opt['param_groups'])==1
    group=opt['param_groups'][0]
    lr=float(group['lr'])
    assert math.isclose(lr,ACTOR_LR,rel_tol=1e-7),lr
    slots=[opt['state'][i] for i in group['params']]
    assert slots and all(int(v['step'])==updates for v in slots)
    row=dict(lr=lr,step=updates,tensors=len(slots),elements=sum(x['exp_avg'].numel() for x in slots))
    for key in ('exp_avg','exp_avg_sq'):
        row[key+'_norm']=math.hypot(*(v[key].detach().cpu().double().norm().item() for v in slots))
        assert 0 < row[key+'_norm'] < math.inf
    rows['actor.0']=row
    return rows


class Average(prior.Average):
    def identity(self):
        return dict(super().identity(),experiment=EXPERIMENT)


class Runtime(prev.Runtime):
    def __init__(self,stack,group,out,logs):
        assert group==GROUP and out==ROOT/GROUP
        spec=spec_for()
        parent=spec['parent_id']
        src=out/'checkpoints/resume.pt'
        importing=not src.is_file()
        if importing:
            src=Path(parent['path'])
            assert src.name=='resume-00330000.pt' and parent['group']=='R0'
        original=prior.original('M25') if importing else spec
        # Parent restoration uses the inherited 3e-4 checks. Resumption uses 1e-4.
        # The parent never has its log offsets or output directory opened for writing.
        with patch.object(prev,'EXPERIMENT',original['experiment']), \
             patch.object(prev,'spec_for',return_value=original), \
             patch.object(train_optim,'digest',original_digest if importing else digest):
            super().__init__(stack,original['group'],START if importing else END,out,logs,src,test=importing)
        stack.enter_context(patch.object(train_optim,'digest',digest))
        saved=torch.load(src,map_location='cpu',mmap=True,weights_only=False)
        assert self.updates==saved['gradient_updates']==saved['readout_updates']==saved['pid_totals']['n']
        assert saved['total_world_steps']==self.vstep*16==self.updates+10000
        assert saved['vector_steps']==self.vstep and self.rep.total_rows==saved['replay_total_rows']
        check_equal(saved['assignment'],self.col.assignment_state(),'assignment')
        if importing:
            assert self.updates==START and self.vstep==21250
            check_equal(saved['model'],torch.load(path_for(START),map_location='cpu',
                        mmap=True,weights_only=False)['model'],'R0 inference / complete')
            self.initial={k:saved[k] for k in FIELDS}
            self.route,self.end,self.spec=group,END,spec
            self.test,self.fork=False,True
            self.wall0=self.eval_seconds=self.io_seconds=self.train_seconds=self.planning_seconds=self.downtime=0.
            self.online._seconds=0.
            prev.restore_logs(logs,out,None)
            # Only an Adam parameter-group scalar is changed; no re-instantiation or moment reset.
            assert len(self.ag.pi_optim.param_groups)==1
            pg=self.ag.pi_optim.param_groups[0]
            assert math.isclose(float(pg['lr']),3e-4)
            pg['lr']=ACTOR_LR
            expected=saved['policy_optimizer']
            expected=dict(expected,param_groups=[dict(expected['param_groups'][0],lr=ACTOR_LR)])
            check_equal(expected,self.ag.pi_optim.state_dict(),'actor_after_lr_change')
            self.imported['restored_before_lr_change']=self.imported['after']
            self.imported['after']=digest({k:v.state_dict() for k,v in self.monitor.opts.items()},
                                          START,self.online.info['offline_updates'])
            base.write_jsonl(logs['optimizer'],dict(step=START,restore=True,groups=self.imported['after'],
                    previous_actor_lr=3e-4,grad_norm=None,clip_rate=None,relative_update=None))
        else:
            assert not self.fork and self.initial['gradient_updates']==START
            assert saved['new_updates']==self.updates-START
        assert self.route==group and self.spec==spec and self.end==END and not self.test
        assert self.learner.update.__func__ is prior.Learner.update
        assert self.learner.objectives.__func__ is prior.ObjectiveD.objectives
        assert self.learner.which==(True,True) and self.ag.branch=='I' and not hasattr(self.learner,'alpha03')
        self.planner=prior.Planner(self.ag,self.online.read)
        self.avg=Average(self,None if importing else saved['ema'])
        self.imported.update(fork=importing,group=group,marker_boundary=OLD_WORLD,assignment_restored=True,
            inherited_changed=int(prior.np.count_nonzero(self.col.ring.mark & prior.CHANGED)),
            occurrence=self.col.occurrence.tolist(),selection=self.col.selected.tolist(),
            planner=True,objectives=self.learner.objectives.__module__+'.'+self.learner.objectives.__qualname__,
            world_steps=self.vstep*16,vector_steps=self.vstep,ema_count=self.avg.count,
            ema_modules=self.avg.modules,actor_lr=ACTOR_LR)
        self.runtime['optimizer_lrs']=self.learning_rates()
        if importing:
            base.atomic_write_json(out/'configs/resolved.json',dict(**spec,runtime=self.runtime,precision=self.precision))
        base.atomic_write_json(out/'configs'/f'import-{self.updates:08d}.json',self.imported)
        check_equal(saved['rng'],base.rng_state(),'after_ema_rng')
        self.verify()
        if importing:
            self.avg.save(self)

    def learning_rates(self):
        rates={f'{k}.{i}':float(g['lr']) for k,opt in self.monitor.opts.items()
               for i,g in enumerate(opt.param_groups)}
        for key,r in rates.items():
            expected={'model.0':9e-5,'actor.0':ACTOR_LR,'readout.0':1e-3}.get(key,3e-4)
            assert math.isclose(r,expected,rel_tol=1e-7),(key,r)
        return rates

    def counts(self):
        self.avg.flush()
        c=super().counts()
        c.update(new_updates=self.updates-START,ema_count=self.avg.count,optimizer_lrs=self.learning_rates(),
                 ema_seconds=self.avg.seconds,ema_io_seconds=self.avg.io_seconds)
        return c

    def weights(self):
        return dict(super().weights(),experiment=EXPERIMENT,parent_id=self.spec['parent_id'],variant='raw')

    def full(self):
        assert self.avg.step==self.updates and self.avg.count==self.updates-START
        return dict(super().full(),ema=self.avg.pack())
