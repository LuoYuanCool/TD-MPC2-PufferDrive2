"""Paired continuations. Serialize exact inner steps, full states only after all 16 updates."""
from contextlib import ExitStack
from time import perf_counter
import argparse
import fcntl
import json
import os
import signal
import math
import torch
from runtime03 import ROOT, START, END, Runtime, base, GROUPS, MILESTONES, LOGS, spec_for, calibration, parent_identity, check_equal, prev


def freeze():
    cal=calibration()
    config=dict(parent=parent_identity(), alpha=cal['alpha'], experiment_groups={g:spec_for(g,cal['alpha']) for g in GROUPS},
                evaluation_steps=list(MILESTONES), total_formal_updates=40000, evaluation_seed=20261119,
                paired_draws=20000, evaluation_planning=False, code_reference='feature/phys-bptt 94803eba')
    dst=ROOT/'configs/experiment.json'
    if dst.exists():
        assert json.loads(dst.read_text())==config
    else:
        base.atomic_write_json(dst,config)


class ExactSteps:
    def __init__(self, state):
        self.pending = None
        if state.route != 'R1':
            return
        # Both the first T1 import and any R1 restart pass this point, after restore.
        from C_v12.learner import Learner
        from objective03 import objectives
        lr = state.learner
        assert isinstance(lr, Learner) and lr.agent is state.ag and lr.pid is state.pid
        assert lr.update.__self__ is lr and lr.update.__func__ is Learner.update
        assert lr.objectives.__self__ is lr and lr.objectives.__func__ is objectives
        assert lr.alpha03 == state.spec['alpha'] == calibration()['alpha'] > 0
        assert getattr(lr, 'aux_probe', None) is None
        self.binding = dict(group=state.route, source=state.imported['source'], restored_at=state.updates,
            pid=os.getpid(), learner=type(lr).__module__+'.'+type(lr).__qualname__,
            update=lr.update.__module__+'.'+lr.update.__qualname__,
            objectives=lr.objectives.__module__+'.'+lr.objectives.__qualname__,
            bound_to_live_learner=True, alpha=lr.alpha03)
        self.dest = state.out/'logs'/f'aux-{state.updates:08d}-{os.getpid()}.json'
        base.atomic_write_json(self.dest, self.binding)
        print('R1 BINDING', self.binding, flush=True)
        if state.updates < END:
            lr.aux_probe = self.observe

    def observe(self, aux, active, a):
        # Read the existing backward on the scalar. Never alter gradients or resample.
        assert aux.requires_grad and a.requires_grad and self.pending is None
        count = int(active.sum())
        if count:
            derivatives = []
            self.pending = (count, aux.detach(), derivatives)
            aux.register_hook(lambda grad: derivatives.append(grad.detach().clone()))

    def start(self,state,actions,row,data,starts,sampled):
        assert row['eligible']==row['primary']['called']

    def updated(self,state,stats):
        k=state.updates
        if self.pending is not None:
            count, aux, derivatives = self.pending
            lr = state.learner
            assert lr.objectives.__self__ is lr and derivatives
            lam = float(state.ag.model.lagrange_multiplier)
            # The final pass is the actual joint Actor loss, after any optional diagnostics.
            actual = float(derivatives[-1])
            expected = lr.alpha03/(1.0+lam)
            assert math.isfinite(float(aux)) and actual > 0 and math.isclose(actual,expected,rel_tol=2e-6)
            assert k == int(state.ag.model.actor_update_count) == state.online.updates == state.pid.total['n']
            record = dict(self.binding, step=k, active_count=count, aux=float(aux),
                alpha_times_aux=float(lr.alpha03*aux), lambda_eff=lam,
                expected_dloss_daux=expected, actual_dloss_daux=actual,
                joint_loss_aux_contribution=float(lr.alpha03*aux/(1.+lam)),
                actor_update_count=int(state.ag.model.actor_update_count))
            base.atomic_write_json(self.dest, record)
            print('R1 ACTOR AUX', record, flush=True)
            self.pending = None
            del lr.aux_probe
        if k not in MILESTONES:
            return
        assert k==state.online.updates==int(state.ag.model.actor_update_count)==state.pid.total['n']
        path=state.out/'checkpoints'/f'step-{k:08d}.pt'
        # Inside a vector: only the eval state is needed. Never snapshot queues here.
        value=state.weights()
        value['checkpoint_kind']='evaluation_only'
        value['update_in_vector']=k-(state.vstep-1)*16+10000
        if path.exists():
            old=torch.load(path,map_location='cpu',weights_only=False,mmap=True)
            for key in ('group','experiment','spec','gradient_updates','model','scale','readout_updates'):
                check_equal(old[key],value[key],key)
            check_equal(old['readout']['params'],value['readout']['params'],'readout')
        else:
            base.atomic_torch_save(value,path)
        base.write_jsonl(state.logs['milestones'],dict(step=k,inner=value['update_in_vector'],
            path=str(path),actor=int(state.ag.model.actor_update_count),readout=state.online.updates))
        print(state.route,'exact evaluation weights',k,'inner',value['update_in_vector'],flush=True)


def train(group):
    branch=ROOT/group
    for name in ('logs','checkpoints','configs'):
        (branch/name).mkdir(parents=True,exist_ok=True)
    ck=branch/'checkpoints'
    complete=branch/'logs/complete.json'
    with ExitStack() as stack:
        lock=stack.enter_context((ROOT/'logs/train.lock').open('a+'))
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        freeze()
        if complete.exists():
            done=json.loads(complete.read_text())
            assert done['gradient_updates']==END and done['group']==group
            assert (ck/'resume-00330000.pt').is_file() and (ck/'final.pt').is_file()
            print(group,'already complete')
            return
        request={'stop':False,'save':False}
        def on_signal(sig,_):
            request['save']=True
            request['stop'] |= sig!=signal.SIGUSR1
        for sig in (signal.SIGUSR1,signal.SIGINT,signal.SIGTERM):
            signal.signal(sig,on_signal)
        logs={name:stack.enter_context((branch/'logs'/f'{name}.jsonl').open('a+',buffering=1)) for name in LOGS}
        state=Runtime(stack,group,branch,logs)
        assert state.ag.cfg.entropy_coef==1e-4 and state.planner is not None
        print('RESTORED',group,'pid',os.getpid(),'source',state.imported['source'],'updates',state.updates,
              'alpha',state.spec['alpha'],'lambda',state.pid.readings['lambda_eff'],
              'lr',{k:info['lr'] for k,info in state.imported['after'].items()},'selected',int(state.col.selected.sum()))
        if state.updates in (320000,330000):
            prev.link_once(ck/'resume.pt',ck/f'resume-{state.updates:08d}.pt')
        probe=ExactSteps(state)
        last=state.updates
        t=perf_counter()
        while state.updates<END:
            initial=state.updates
            row=state.vector(probe=probe)
            u=state.updates
            assert u-initial==16
            elapsed=perf_counter()-t
            if u==START+16 or u%2000==0 or elapsed>=60:
                print(base.now_iso(),group,u,'updates +',u-START,'speed',round((u-last)/elapsed,3),
                      'lambda',state.pid.readings['lambda_eff'],'plans in latest tick',row['eligible'],
                      'peak MiB',round(torch.cuda.max_memory_allocated()/2**20),flush=True)
                t=perf_counter()
                last=u
            if u%2000==0 or request['save'] or initial//5000!=u//5000:
                state.checkpoint()
                if request['stop']:
                    print(group,'paused',u,flush=True)
                    raise SystemExit(75)
                request['save']=False
        state.verify()
        assert all((ck/f'step-{k:08d}.pt').is_file() for k in MILESTONES)
        assert all((ck/f'resume-{k:08d}.pt').is_file() for k in (320000,330000))
        prev.link_once(ck/f'step-{END:08d}.pt',ck/'final.pt')
        base.atomic_write_json(complete,dict(**state.counts(),group=group,timestamp=base.now_iso(),
                   final_metrics=state.metrics,pid=state.pid.readings,lifecycle=state.col.lifecycle_summary(END),
                   sampling=state.env.sampling_summary()))
        print('FINISHED',group,state.updates)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--group',choices=GROUPS,required=True)
    train(cli.parse_args().group)
