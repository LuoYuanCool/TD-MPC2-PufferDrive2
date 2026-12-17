"""Seed 1. Resume D@300K once per branch, or the branch's own atomic checkpoint."""
import argparse
import dataclasses
import fcntl
import hashlib
from functools import lru_cache
from unittest.mock import patch
import json
import os
import signal
import subprocess
import sys
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
from time import perf_counter, time
started = perf_counter()

import numpy as np
import torch

from pilot_model import ROOT as OLD, B_P, create_agent, cv4, Replay, VehicleEnv
from train import route_spec, restore_agent, link_once
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from train_marks import MarkedCollector
from train_optim import Monitor, audit_restore, check_equal

base = cv4.base
EXPERIMENT = 'vehicle_v1/pilot_02_mppi'
PARENT = OLD/'D/checkpoints/resume-00300000.pt'
REPORTS = ROOT/'train_reports'
LOGS = ('training','episodes','feedback','samples','collection','committed','optimizer','safety_grad','m1','milestones')


def spec_for(group, end):
    assert group in ('T0','T1') and end in (310000,330000)
    spec = route_spec('D')
    spec.update(experiment=EXPERIMENT, group=group, start_updates=300000, route_end=end,
        online_mppi=group=='T1', milestones=list(range(310000, end+1, 10000)),
        initialization='pilot_01/D@300000', methods=dict(T0='D', T1='D'),
        training_order=['T0','T1'], formal_new_updates={k:end-300000 for k in ('T0','T1')},
        total_experiment_updates=2*(end-300000), parent=str(PARENT),
        selection=dict(probability=.25, hash='blake2b-64 big endian, vehicle_v1:1:slot:occurrence < 2^62',
                       occurrence='1-based, counted per environment at native scene_reset only',
                       old_scenes='actor', eligible='active first and clean before action',
                       random_actor_first=True, report_max_abs_gt=1e-5),
        collection='S' if group=='T1' else 'stochastic_actor')
    assert spec['method']=='D' and spec['reward_bptt'] and spec['risk_bptt'] and not spec['event_depth_supervision']
    return spec


def fingerprint(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(4<<20), b''):
            h.update(block)
    return h.hexdigest()


@lru_cache(maxsize=1)
def frozen_training_pool(map_dir, validation_dir, num_maps):
    """Use the enumerated vehicle_v1 admission list, preserving the sampler's exact order."""
    root=ROOT.parent
    train=json.loads((root/'manifests/train.json').read_text())
    fixed=json.loads((root/'manifests/fixed.json').read_text())
    info=json.loads((root/'configs/training_scene_isolation.json').read_text())
    assert map_dir==train['map_dir'] and validation_dir==fixed['map_dir']
    assert num_maps==info['candidate_maps']==info['unique_training_headers']==10000
    assert train['map_ids']==[s['map_id'] for s in train['scenes']]==list(range(num_maps))
    train_ids={s['scenario_id'] for s in train['scenes']}
    fixed_ids={s['scenario_id'] for s in fixed['scenes']}
    assert len(fixed_ids)==256 and len(train_ids)==num_maps and not fixed_ids.intersection(train_ids)
    assert info['missing_paths']==info['excluded_validation_overlap']==info['excluded_duplicate_train_ids']==0
    return np.asarray(train['map_ids'],np.int32),info


def parent_stat():
    return [PARENT.stat().st_size, PARENT.stat().st_mtime_ns]


def source_hashes():
    files=[ROOT/p for p in ('local02.py','run.sh','train02.py','train_optim.py','train_marks.py','planner02.py','configs/search.json')]
    files += [OLD/p for p in ('pilot_model.py','train.py','readout.py','configs/experiment.json')]
    files += [ROOT.parent/p for p in ('env.py','manifests/train.json','manifests/fixed.json','configs/training_scene_isolation.json')]
    files += [ROOT.parents[1]/p for p in ('C_v12/learner.py','C_v12/cv12_model.py','C_v12/cv12_replay.py',
              'C_v11/readout.py','C_v11/imagination.py','C_v9/cv9_model.py','C_v4/replay.py')]
    return {str(p.relative_to(ROOT.parents[1])):fingerprint(p) for p in files}


def freeze(end):
    assert (ROOT/'frozen_report.md').is_file() and json.loads((ROOT/'budget.json').read_text())['end']==end
    tests = json.loads((REPORTS/'restore.json').read_text())
    assert tests['pass'] and tests['parent_stat']==parent_stat()
    src=source_hashes()
    assert tests['source']==src, 'Training sources changed after disposable restore tests'
    config = ROOT/'train_configs/branches.json'
    obj = dict(parent=str(PARENT), parent_stat=parent_stat(), sha256=tests['parent_sha256'], sources=src,
               original_budget=json.loads((ROOT/'budget.json').read_text()),
               differences=dict(T0='original stochastic Actor',T1='same, S override on eligible assigned cars'),
               T0=spec_for('T0',end), T1=spec_for('T1',end))
    if config.exists():
        assert json.loads(config.read_text())==obj
    else:
        base.atomic_write_json(config,obj)


def restore_logs(logs, out, offsets):
    for k,f in logs.items():
        start = offsets[k] if offsets else 0
        if f.tell() < start:
            raise RuntimeError(f'Missing committed rows for {k}: {f.tell()} < {start}')
        if f.tell()>start:
            # Only new, branch-private uncommitted tails can be archived.
            f.seek(start)
            with (out/'logs'/f'{k}.uncommitted.{datetime.now():%Y%m%d%H%M%S%f}.jsonl').open('x') as archive:
                archive.write(f.read())
            f.truncate(start)
        f.seek(0,2)


class Runtime:
    """A full isolated D continuation. Extra arrays are observability data, never learner inputs."""
    def __init__(self, stack, route, end, out, logs, source, *, test=False):
        self.spec=spec=spec_for(route,end)
        self.route,self.end,self.out,self.logs=route,end,out,logs
        self.test=test
        self.fork=source==PARENT
        saved=torch.load(source, weights_only=False, map_location='cpu', mmap=True)
        self.updates=u=int(saved['gradient_updates'])
        self.vstep=int(saved['vector_steps'])
        if self.fork:
            assert (saved['experiment'],saved['group'],u)==('vehicle_v1/pilot_01','D',300000)
            assert saved['spec']==route_spec('D') and saved['spec']['seed']==1
        else:
            assert saved['experiment']==EXPERIMENT and saved['group']==route and saved['spec']==spec
        assert 300000<=u<=end and u==saved['readout_updates']==saved['pid_totals']['n']
        self.precision=base.enforce_strict_fp32(1,label=f'{route}{" temporary" if test else ""}')
        cfg0,_=cv4.load_spowl_cfg_and_safety(lr=spec['learning_rate'],compile_flag=True,seed=1)
        from vehicle_v1.env import cv6_env
        with patch.object(cv6_env.cv4,'training_pool',frozen_training_pool):
            env=self.env=VehicleEnv(cfg0.drive_map_dir,cfg0.drive_envs,1,cfg0.drive_workers,evaluation=False,route='Global')
        stack.callback(env.close)
        assert env.pool_info['candidate_maps']==10000 and env.size==16
        assert env.max_steps==90 and env.actor_observations().shape[-1]==1126
        assert u==self.vstep*env.size-spec['warmup_world_steps']==saved['training_world_steps']
        self.layout=base.layout_of(env.envs[0])
        assert saved['native_layout']==self.layout
        ag,cfg,safety=create_agent(env.envs[0],'D',seed=1)
        ag.cfg=cfg=dataclasses.replace(cfg, work_dir=str(out),drive_output=str(out))
        self.ag=ag
        self.discounts=dict(reward=float(ag.discount),cost=float(ag.cost_discount))
        assert self.discounts==saved['effective_discounts']==dict(reward=.95,cost=.997)
        assert ag.gamma_goal==spec['gamma_goal']==.99 and ag.branch=='I'
        assert ag.factor and ag.constrain_p and ag.mode=='fixed_length'
        self.runtime=runtime=json.loads(json.dumps(dict(
            trainable_parameters=sum(p.numel() for p in ag.model.parameters() if p.requires_grad and not p.is_meta),
            task_parameters=sum(p.numel() for p in ag.model.task_values.parameters() if not p.is_meta),
            algorithm=dataclasses.asdict(cfg), safety=safety,replay_capacity=spec['replay_capacity'],
            native=dict(env.cfg), native_layout=self.layout, effective_discounts=self.discounts),default=str))
        prior=saved['runtime']
        for k in ('algorithm','trainable_parameters','task_parameters','safety','native','replay_capacity'):
            left,right=prior[k],runtime[k]
            if k=='algorithm':
                left=dict(left, work_dir=str(out), drive_output=str(out))
            check_equal(left,right,k)
        self.learner=learner=restore_agent(ag,spec,saved)
        self.online=online=learner.online
        self.pid=pid=learner.pid
        self.cal=saved['calibration']
        assert self.cal['b_P']==B_P and learner.which==(True,True) and learner.h==3
        assert pid.calibration==saved['calibration_100k'] and pid.calibration['step']==100000
        assert pid.total['n']==u and pid.post_total['n']==u-100000
        check_equal(saved['learner'],learner.state_dict(),'learner')
        self.imported=audit_restore(ag,online,saved)
        learner.logs=logs
        self.rep=rep=Replay(cfg,spec['recent_replay_rows'],90,spec['mode'])
        assert rep.capacity==1000000 and rep.recent_rows==200000 and cfg.batch_size==256
        rep.restore(saved['replay'])
        assert rep._buffer._writer._cursor==rep.total_rows%rep.capacity
        assert rep.rng.bit_generator.state==saved['replay']['rng']
        self.col=col=MarkedCollector(env,rep.capacity,rep.total_rows)
        env.restore(saved['simulator'])
        col.restore(saved['collector'])
        assert np.array_equal(env.obs_all,saved['simulator']['obs_all'],equal_nan=True)
        assert np.array_equal(env.maps,saved['simulator']['maps']) and np.array_equal(env.ticks,saved['simulator']['ticks'])
        assert np.all(col.pref[env.active_mask.astype(bool)]==env.conditions[env.active_mask.astype(bool)])
        self.agents=int(saved['agent_transitions'])
        self.formal_agents=int(saved['training_agent_transitions'])
        self.warmup=saved['warmup']
        self.warm_committed=saved['warmup_committed']
        self.metrics,self.grad=saved['last_metrics'],saved['grad_diag']
        self.wall0,self.eval_seconds,self.io_seconds,self.train_seconds,self.planning_seconds,self.downtime=0.,0.,0.,0.,0.,0.
        if self.fork:
            assert rep.total_rows==saved['replay_total_rows']
            assert not col.selected.any() and not col.flags.any()
            self.initial={k:saved[k] for k in ('gradient_updates','readout_updates','vector_steps','total_world_steps',
                'agent_transitions','training_agent_transitions','replay_total_rows','replay_committed_transitions',
                'train_seconds','eval_seconds','wall_seconds','readout_seconds','pid_readings')}
            online._seconds=0.
        else:
            self.initial=saved['initial_counts']
            col.restore_assignment(saved['assignment'])
            self.train_seconds,self.planning_seconds=saved['train_seconds'],saved['planning_seconds']
            self.eval_seconds,self.io_seconds=saved['eval_seconds'],saved['checkpoint_seconds']
            self.wall0=saved['wall_seconds']
            self.downtime=saved['downtime_seconds']
            marker=out/'logs/last_boundary.json'
            if marker.exists():
                m=json.loads(marker.read_text())
                if m['updates']==u:
                    self.wall0,self.eval_seconds,self.io_seconds=m['wall_seconds'],m['eval_seconds'],m['checkpoint_seconds']
                    self.downtime=m['downtime_seconds']+max(0.,time()-m['at']-(perf_counter()-started))
        self.verify()
        self.monitor=Monitor(ag,online,saved.get('norm_history',()))
        self.planner=None
        if route=='T1':
            from planner02 import Planner
            self.planner=Planner(ag,online.read)
        assert not ag.model.training and not online.read.training
        self.imported.update(source=str(source),fork=self.fork,updates=u,readout_updates=online.updates,
             optimizer_schedule='constant',pid=pid.readings.copy(), calibration=pid.calibration, total_rows=rep.total_rows,
             cursor=int(rep._buffer._writer._cursor), episodes=rep.num_eps,ticks=env.ticks.tolist(),
             live_first=int((col.scene_life==1).sum()),selected=int(col.selected.sum()),flags=int((col.flags&8!=0).sum()),
             model_method='D', learner=list(learner.which),event_depth_supervision=False,branch=ag.branch)
        if not test:
            restore_logs(logs,out, None if self.fork else saved['offsets'])
            base.atomic_write_json(out/'configs'/f'import-{u:08d}.json',self.imported)
            if self.fork:
                base.atomic_write_json(out/'configs/resolved.json',dict(**spec,runtime=runtime, precision=self.precision))
            base.write_jsonl(logs['optimizer'],dict(step=u,restore=True,groups=self.imported['after'],
                     grad_norm=None,clip_rate=None,relative_update=None,note='No update before first step.'))
        base.restore_rng(saved['rng'])
        check_equal(base.rng_state(),saved['rng'],'rng')

    def verify(self):
        u=self.updates
        assert u==self.vstep*self.env.size-10000==int(self.ag.model.actor_update_count)==self.online.updates==self.pid.total['n']
        r=self.rep
        assert not (r.pending or r.queue or r.full)
        assert r.mc['completed']==r.mc['vehicles']==r.counts['vehicles']==self.pid.readings['vehicles']
        assert r.mc['actions']==r.mc['completed_actions']
        assert r.total_rows==r.num_eps+self.col.total_committed_transitions
        assert self.pid.post_total['n']==u-100000

    def counts(self):
        u=self.updates
        r=self.rep
        return dict(gradient_updates=u,new_updates=u-300000,initial_counts=self.initial,
            vector_steps=self.vstep,total_world_steps=self.vstep*16, training_world_steps=u,
            new_world_steps=self.vstep*16-self.initial['total_world_steps'],
            agent_transitions=self.agents,training_agent_transitions=self.formal_agents,
            new_agent_transitions=self.agents-self.initial['agent_transitions'],
            replay_committed_transitions=self.col.total_committed_transitions,
            new_replay_transitions=self.col.total_committed_transitions-self.initial['replay_committed_transitions'],
            replay_total_rows=int(r.total_rows), supervision=r.supervision_summary(),mc=dict(r.mc),cost_totals=dict(r.totals),
            pid_totals=self.pid.total,pid_post=self.pid.post_total,calibration_100k=self.pid.calibration,
            warmup=self.warmup,warmup_committed=self.warm_committed,first_risk=self.learner.first_risk,
            readout_updates=self.online.updates,readout_seconds=self.online.seconds,
            train_seconds=self.train_seconds,eval_seconds=self.eval_seconds,planning_seconds=self.planning_seconds,
            wall_seconds=self.wall0+perf_counter()-started,downtime_seconds=self.downtime,checkpoint_seconds=self.io_seconds,
            peak_gpu_bytes=torch.cuda.max_memory_allocated())

    def weights(self):
        return dict(**self.counts(),experiment=EXPERIMENT,group=self.route,route='Global',
            spec=self.spec,native_layout=self.layout,runtime=self.runtime,effective_discounts=self.discounts,
            model=self.ag.model.state_dict(),scale=self.ag.scale.state_dict(),readout=self.online.state_dict(),
            learner=self.learner.state_dict(),last_metrics=self.metrics,grad_diag=self.grad,calibration=self.cal,
            pid_readings=self.pid.readings,cost_limit=self.pid.scale*self.pid.readings['d_k'])

    def full(self):
        self.verify()
        self.monitor.flush()
        return dict(**self.weights(),optimizer=self.ag.optim.state_dict(),policy_optimizer=self.ag.pi_optim.state_dict(),
            simulator=self.env.save(),replay=self.rep.save_state(),collector=self.col.save(),
            rng=base.rng_state(),assignment=self.col.assignment_state(),norm_history=self.monitor.history,
            offsets={k:v.tell() for k,v in self.logs.items()})

    def boundary(self):
        base.atomic_write_json(self.out/'logs/last_boundary.json',dict(updates=self.updates,at=time(),
              wall_seconds=self.wall0+perf_counter()-started,eval_seconds=self.eval_seconds,
              checkpoint_seconds=self.io_seconds,downtime_seconds=self.downtime))

    def checkpoint(self):
        t=perf_counter()
        ck=self.out/'checkpoints'
        for f in self.logs.values():
            f.flush()
            os.fsync(f.fileno())
        base.atomic_torch_save(self.full(),ck/'resume.pt')
        if self.updates in self.spec['milestones']:
            link_once(ck/'resume.pt',ck/f'resume-{self.updates:08d}.pt')
        self.io_seconds+=perf_counter()-t
        self.boundary()

    def evaluate(self):
        k=self.updates
        ck=self.out/'checkpoints'
        link_once(ck/'resume.pt',ck/f'resume-{k:08d}.pt')
        light=ck/f'step-{k:08d}.pt'
        if not light.exists():
            t=perf_counter()
            base.atomic_torch_save(self.weights(),light)
            self.io_seconds+=perf_counter()-t
        marker=self.out/'logs'/f'fixed_A_{k}.json'
        if not marker.exists():
            t=perf_counter()
            subprocess.run(['./run.sh','eval02.py','--group',self.route,'--step',str(k),
                            '--cohort','fixed','--mode','A'],cwd=ROOT,check=True)
            self.eval_seconds+=perf_counter()-t
            base.atomic_write_json(marker,dict(group=self.route,updates=k,weights=str(light)))
            self.boundary()

    def vector(self, *, disable=False, discard=False, probe=None):
        t0=perf_counter()
        world=(self.vstep+1)*16
        col,rep=self.col,self.rep
        planner=None if disable else self.planner
        k0=self.updates
        actions,row=col.step(self.env,self.ag,planner,rep,self.logs['episodes'],world,discard=discard)
        self.vstep+=1
        self.planning_seconds+=row['planning_seconds']
        self.agents+=row['all']['n']
        self.formal_agents+=row['all']['n']
        lam=self.pid.readings['lambda_eff']
        if rep.pending:
            assert [x['cost'] for x in col.committed]==rep.pending
            self.pid.refresh(rep.pending,k0+1)
            base.write_jsonl(self.logs['feedback'],dict(**self.pid.readings,lambda_previous=lam,
                new_vehicles=len(col.committed), new_incidents=sum(x['incident'] for x in col.committed)))
        base.write_jsonl(self.logs['collection'], dict(first_update=k0+1,lambda_eff=self.pid.readings['lambda_eff'],
                          previous_lambda=lam,**row))
        data,starts,sampled=col.sample(rep,16,world)
        batches=base.UpdateBatches(data,rep)
        long=(data['initial_goal_distance'][:,0:1,:,None]>=100).to(self.ag.device,non_blocking=True)
        nconsumed=0
        before_task=rep.counts['actions']
        before_safe=rep.mc['actions']
        if probe is not None:
            probe.start(self, actions,row,data,starts,sampled)
        for j in range(16):
            k=self.updates+1
            outcome=rep.pop_outcome(world,16-j)
            if outcome is not None:
                n=len(rep.joint['lengths'])
                done=col.committed[nconsumed:nconsumed+n]
                assert n==len(done) and done[-1]['uid']==rep.mc['last_consumed_id']
                for record in done:
                    base.write_jsonl(self.logs['committed'],dict(step=k,lambda_eff=self.pid.readings['lambda_eff'],
                                     previous_lambda=lam,**record))
                nconsumed+=n
            batch=(*batches.sample(),long[j])
            diag=k%2000==0
            record=self.monitor.first or k%10000==0
            with self.monitor.capture(record):
                stats,grads=self.learner.update(batch,self.updates,outcome=outcome,compute_grad_diag=diag)
            self.updates=k
            self.monitor.first=False
            rec=self.monitor.record(stats,k,record)
            if rec is not None:
                base.write_jsonl(self.logs['optimizer'],rec)
            if probe is not None:
                probe.updated(self,stats)
            if self.learner.task_diag is not None:
                base.write_jsonl(self.logs['safety_grad'],dict(step=k,**self.learner.task_diag,**(rep.joint or {})))
            if diag:
                self.metrics={key:float(v) for key,v in stats.items()}
                self.grad={key:float(v) for key,v in grads.items() if v is not None}
                if not np.isfinite([*self.metrics.values(),*self.grad.values()]).all():
                    raise FloatingPointError(f'Non-finite learner diagnostics at {k}')
        self.verify()
        assert nconsumed==len(col.committed)
        assert rep.counts['actions']-before_task==sum(x['task']['n'] for x in col.committed)
        assert rep.mc['actions']-before_safe==sum(x['safety']['n'] for x in col.committed)
        base.write_jsonl(self.logs['samples'],dict(first_update=k0+1,**sampled))
        self.train_seconds+=perf_counter()-t0
        if self.updates%2000==0:
            base.write_jsonl(self.logs['training'],dict(**self.counts(),metrics=self.metrics,grad_diag=self.grad,
                    empirical=self.pid.readings,replay_age=rep.age_statistics(),map_sampling=self.env.sampling_summary(),
                    captured=self.learner._wm_update_captured.graph is not None,timestamp=base.now_iso()))
        return row


def run(route,end):
    out=ROOT/route
    for sub in ('configs','logs','checkpoints'):
        (out/sub).mkdir(parents=True,exist_ok=True)
    ck=out/'checkpoints'
    with ExitStack() as stack:
        lock=stack.enter_context((ROOT/'train_configs'/'train.lock').open('a+'))
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        freeze(end)
        done=out/'logs/complete.json'
        if done.exists():
            assert json.loads(done.read_text())['gradient_updates']==end
            print(route, 'already completed',end)
            return
        resume=ck/'resume.pt'
        source=resume if resume.exists() else PARENT
        if source==PARENT and list(ck.glob('step-*.pt')):
            raise RuntimeError('Existing milestone without rolling checkpoint. Preserve the existing branch.')
        logs={k:stack.enter_context((out/'logs'/f'{k}.jsonl').open('a+',buffering=1)) for k in LOGS}
        state=Runtime(stack,route,end,out,logs,source)
        print(f'{route}: restored {source}, at {state.updates:,} → {end:,}; D PID={state.pid.readings["lambda_eff"]:.7f}',flush=True)
        if state.updates in state.spec['milestones']:
            state.evaluate()
        signals={'save':False,'stop':False}
        def request(sig,_):
            signals['save']=True
            signals['stop']|=sig!=signal.SIGUSR1
        for s in (signal.SIGINT,signal.SIGUSR1,signal.SIGTERM):
            signal.signal(s,request)
        k0=state.updates
        t0=perf_counter()
        while state.updates<end:
            state.vector()
            k=state.updates
            if perf_counter()-t0>=30 or k%2000==0:
                print(f'{route}: {k:,}/{end:,}, {(k-k0)/(perf_counter()-t0):.2f} updates/s, '
                      f'lambda={state.pid.readings["lambda_eff"]:.6f}, active scenes={int(state.col.selected.sum())}',flush=True)
                k0,t0=k,perf_counter()
            due=k in state.spec['milestones']
            if due:
                base.write_jsonl(logs['milestones'],state.counts())
            if due or signals['save']:
                state.checkpoint()
                if signals['stop']:
                    print(route,'Paused at',k,flush=True)
                    raise SystemExit(75)
                signals['save']=False
            if due:
                state.evaluate()
                k0,t0=k,perf_counter()
                if signals['stop']:
                    raise SystemExit(75)
        state.verify()
        assert all((out/'logs'/f'fixed_A_{s}.json').exists() for s in state.spec['milestones'])
        link_once(ck/f'step-{end:08d}.pt',ck/'final.pt')
        base.atomic_write_json(done,dict(**state.counts(),group=route,timestamp=base.now_iso(),final_metrics=state.metrics,
              pid=state.pid.readings,lifecycle=state.col.lifecycle_summary(end),sampling=state.env.sampling_summary()))
        print(route,'completed',end,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group',required=True,choices=('T0','T1'))
    parser.add_argument('--end',required=True,type=int,choices=(310000,330000))
    args=parser.parse_args()
    (ROOT/'train_configs').mkdir(exist_ok=True)
    run(args.group,args.end)
