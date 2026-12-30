"""Pilot24. Single seed 1 continuation, hard ceiling 140000."""
import dataclasses

import subprocess
import sys
from datetime import datetime
import argparse
from contextlib import ExitStack
import fcntl
import json
import math
import os
from pathlib import Path
import signal
from time import perf_counter
started=perf_counter()
from datetime import timezone

import numpy as np
import torch

from pilot_model import (ROOT, B_P, create_agent, cv4, policy_actions, Collector, Replay,
                         VehicleEnv, fit, Learner)
from readout import OnlineReadout, DplusReadout

base = cv4.base
P24=ROOT.parent.parent
PARENT=P24/'fast/parent/resume-00100000.pt'
from plan24 import RUN,restore,names,policy_state,digest
from prepare24 import rd,save,write,sha
import time
PARENT_CHECK = ROOT/'reports/parent_check.json'
EXPERIMENT = 'vehicle_v1/pilot_01'


def route_spec(route):
    spec = json.loads((ROOT/'configs/experiment.json').read_text())
    assert spec['experiment'] == EXPERIMENT and route in spec['training_order']
    method = spec['methods'][route]
    start = 0 if route == 'common' else 100000
    end = start + spec['formal_new_updates'][route]
    milestones = [s for s in spec['milestones'] if start < s <= end or s == start == 0]
    spec.update(group=route, method=method, seed=1, mode=spec['modes'][method],
                actor_constraint=True, route_end=end, start_updates=start, gamma_goal=spec['goal_discount'],
                output_classes=93, outcome_supervision=True, initialization='parent_100k' if start else 'scratch',
                event_depth_supervision=route == 'Dplus', milestones=milestones, **spec['design'][method])
    assert spec['reward_bptt'] and spec['risk_bptt'] == (route in ('D','Dplus'))
    assert sum(spec['formal_new_updates'].values()) == 700000
    return spec


def warm_start(env,agent,collector,replay,spec,log):
    assert not agent.optim.state and not agent.pi_optim.state
    assert not replay.total_rows and not int(agent.model.actor_update_count)
    print("Random start: seed=1, rows=0, actor_steps=0, optimizers empty",flush=True)
    start=perf_counter()
    selected=np.ones(env.size,dtype=bool)
    actions=np.zeros((env.size,env.cap,2),dtype=np.float32)
    total=0
    for tick in range(1,626):
        active=env.active_mask.astype(bool)
        actions.fill(0.)
        actions[active]=np.random.uniform(-1,1,size=(active.sum(),2)).astype(np.float32)
        step=env.step_all_agents(actions,selected)
        info=collector.observe_and_commit(env,actions,step,replay,log,tick*env.size)
        total+=int(info['agent_transitions'])
    assert tick*env.size==spec['warmup_world_steps']==10000 and replay.num_eps>0
    assert replay.counts['warmup']==replay.num_eps and not (replay.queue or replay.full or replay.pending)
    warm=dict(vector_steps=tick,vehicles=total,committed=collector.total_committed_transitions,
              lives=replay.num_eps,seconds=perf_counter()-start)
    online=fit(agent,replay,spec) if spec['imagine_h'] else None
    warm['readout']=online.info if online else None
    assert not agent.optim.state and not agent.pi_optim.state and not int(agent.model.actor_update_count)
    return warm,online


def restore_agent(agent,spec,saved):
    cal=saved['calibration']
    assert cal['b_P']==B_P
    state=saved['readout']
    assert (state is None)==(spec['imagine_h']==0)
    if state is not None:
        assert state['updates']==saved['gradient_updates']
    rd=(DplusReadout(state,agent.device,agent.model) if spec['event_depth_supervision']
        else OnlineReadout(state,agent.device))
    # V2 constructor validates the legacy prefix. Restore all named parameters before loading Adam.
    group=agent.pi_optim.param_groups[0]
    if hasattr(agent.model,'_plan'):
        both=group['params']
        assert len(both)==28 and all(a is b for a,b in zip(both[10:],agent.model._plan.parameters(),strict=True))
        group['params']=both[:10]
        try:learner=Learner(agent,cal,spec,rd)
        finally:group['params']=both
        learner.pi_params=tuple(both)
    else:learner=Learner(agent,cal,spec,rd)
    agent.load(saved)
    agent.optim.load_state_dict(saved["optimizer"])
    agent.pi_optim.load_state_dict(saved["policy_optimizer"])
    agent.scale.load_state_dict(saved["scale"])
    learner.load_state_dict(saved['learner'])
    assert learner.pid.scale==cal['b_P']
    assert learner.route=='I' and agent.branch=='I'
    assert learner.pid.total['n']==saved['gradient_updates']
    assert learner.which == (True,spec['risk_bptt'])
    assert learner.online.updates == int(agent.model.actor_update_count) == saved['gradient_updates']
    return learner


def link_once(source, dst):
    if dst.exists():
        if not os.path.samefile(source, dst):
            raise RuntimeError(f"Existing immutable checkpoint differs from {source}: {dst}")
    else:
        os.link(source, dst)


def run(route, until=None):
    os.chdir(P24)
    assert route=='D' and until==140000 and os.environ['ARM']=='P24C' and os.environ['MODE']=='D'
    assert Path('evidence/formal_lock.json').exists()
    assert not Path('evidence/final_lock.json').exists()
    spec = route_spec(route)
    assert json.loads((ROOT/'configs/entropy.json').read_text())['choice'] == 'old'
    if route != 'common':
        assert route == 'D' and PARENT.is_file()
        assert (ROOT/'common/logs/complete.json').is_file()
    out = ROOT / route
    for sub in ("logs", "configs", "checkpoints"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    warmup = spec["warmup_world_steps"]
    budget = spec["route_end"]
    target = budget if until is None else until
    if target < spec["start_updates"] or target <= 0 or target > budget or target % spec["parallel_envs"]:
        raise ValueError(f"--until must be a multiple of {spec['parallel_envs']} in (0, {budget}]")
    seed = spec["seed"]
    with ExitStack() as stack:
        lock = stack.enter_context((out / "logs/train.lock").open("a+"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (out / "logs/complete.json").is_file():
            print(f"{route} already completed", flush=True)
            return
        precision = base.enforce_strict_fp32(seed, label=f"{EXPERIMENT}/{route}")
        cfg0, _ = cv4.load_spowl_cfg_and_safety(lr=spec["learning_rate"], compile_flag=True, seed=seed)
        from train02 import frozen_training_pool
        from vehicle_v1.env import cv6_env
        from unittest.mock import patch
        def cached_pool(directory,validation_dir,num_maps):
            assert Path(directory)==P24/'cache/maps'
            return frozen_training_pool(cfg0.drive_map_dir,validation_dir,num_maps)
        with patch.object(cv6_env.cv4,'training_pool',cached_pool):
            env = VehicleEnv(str(P24/'cache/maps'), cfg0.drive_envs, seed, cfg0.drive_workers, evaluation=False, route="Global")
        stack.callback(env.close)
        if env.pool_info["candidate_maps"] != 10000:
            raise ValueError(f"Unexpected vehicle training pool {env.pool_info}")
        agent, cfg, safety = create_agent(env.envs[0],spec["method"],seed=seed)
        assert math.isclose(cfg.entropy_coef,spec['entropy_coef'])
        collector=Collector(env)
        replay=Replay(cfg,spec['recent_replay_rows'],env.max_steps,spec['mode'])
        discounts = dict(reward=float(agent.discount), cost=float(agent.cost_discount))
        layout = base.layout_of(env.envs[0])
        assert spec["loss_coefficients"] == dict(consistency=cfg.consistency_coef,reward=cfg.reward_coef,
            value=cfg.value_coef,termination=cfg.termination_coef,cost=safety["cost_coef"],
            cost_value=safety["cvalue_coef"],task=cfg.value_coef)
        assert spec['gamma_goal'] == getattr(agent,'gamma_goal',None)
        assert discounts == {"reward":0.95,"cost":0.997}
        assert env.max_steps == 90 and env.actor_observations().shape[-1] == 1126
        runtime = dict(trainable_parameters=sum(p.numel() for p in agent.model.parameters() if p.requires_grad and not p.is_meta),
                       task_parameters=sum(p.numel() for p in agent.model.task_values.parameters() if not p.is_meta),
                       algorithm=dataclasses.asdict(cfg), safety=safety, replay_capacity=replay.capacity,
                       native=dict(env.cfg), native_layout=layout, effective_discounts=discounts)
        runtime = json.loads(json.dumps(runtime,default=str))
        assert env.size == spec["parallel_envs"] and cfg.batch_size == spec["batch_size"] and cfg.horizon == spec["horizon"]
        assert replay.capacity == spec["replay_capacity"] and cfg.steps == cv4.BUDGET_END
        assert math.isclose(agent.pi_optim.param_groups[0]["lr"], spec["learning_rate"])
        assert math.isclose(agent.optim.param_groups[0]["lr"], spec["learning_rate"]*spec["encoder_lr_scale"])
        ck = P24/'fast/checkpoints'
        resume = ck / "resume.pt"
        fresh_run=not resume.exists()
        fork=fresh_run and route!='common'
        initial_counts={}
        wall_offset=0.
        overhead=0.
        downtime=0.
        logs = {key: stack.enter_context((out / f"logs/{key}.jsonl").open("a+", buffering=1))
                for key in ("episodes","training","safety_grad","feedback","m1","milestones","samples","progress")}
        updates = vstep = total_agents = training_agents = warm_committed = 0
        elapsed = 0.
        eval_time=0.
        metrics, grad = {}, {}
        assert not fresh_run or fork, 'must use a shared parent checkpoint'
        if not fresh_run or fork:
            source = PARENT if fork else resume
            owner = 'common' if fork else route
            saved = torch.load(source, weights_only=False, mmap=True, map_location="cpu")
            if (saved["experiment"]!=EXPERIMENT or saved["group"]!=owner or saved["spec"]!=route_spec(owner)
                or saved["effective_discounts"]!=discounts or saved['native_layout']!=layout):
                raise ValueError("Resume configuration or effective discounts differ")
            learner=restore(agent,spec,saved,restore_agent)
            runtime['trainable_parameters']+=169336
            runtime.update(plan_parameters=169336,plan='Pilot24Plan',arm24='P24C')
            learner.logs=logs
            calibration=saved['calibration']
            online=learner.online
            replay.restore(saved["replay"])
            env.restore(saved["simulator"])
            collector.restore(saved["collector"])
            updates, vstep = saved["gradient_updates"], saved["vector_steps"]
            total_agents, training_agents = saved["agent_transitions"], saved["training_agent_transitions"]
            warm_committed, elapsed = saved["warmup_committed"], saved["train_seconds"]
            eval_time=saved["eval_seconds"]
            metrics,grad=saved['last_metrics'],saved['grad_diag']
            initial_counts=saved['initial_counts']
            warm=saved['warmup']
            wall_offset=saved['wall_seconds']
            overhead=saved['checkpoint_seconds']
            timing=out/'logs/last_boundary.json'
            if fork:
                assert updates==100000 and learner.pid.calibration['step']==100000
                assert learner.pid.total['active']==0 and not learner.first_risk
                assert not (replay.pending or replay.full or replay.queue)
                assert int(learner.online.updates)==updates
                initial_counts={key:saved[key] for key in ('gradient_updates','vector_steps','total_world_steps',
                    'training_world_steps','agent_transitions','training_agent_transitions','replay_committed_transitions',
                    'readout_updates','readout_seconds','warmup_committed','train_seconds','eval_seconds','wall_seconds')}
                online._seconds=elapsed=wall_offset=overhead=eval_time=0.
                base.atomic_write_json(out/'configs/calibration.json',learner.pid.calibration)
            elif timing.exists():
                timing=json.loads(timing.read_text())
                if timing['step']==updates:
                    wall_offset,overhead,eval_time=timing['wall'],timing['checkpoint'],timing['evaluation']
                    downtime=timing['downtime']+max(0.,datetime.now(timezone.utc).timestamp()-timing['time']-perf_counter()+started)
            # Preserve uncommitted tail records separately after an interrupted save.
            for key, log in logs.items():
                offset = 0 if fork else saved["offsets"][key]
                if log.tell() < offset:
                    raise RuntimeError(f"Missing committed {route}/{key} records")
                if log.tell() > offset:
                    log.seek(offset)
                    tail = out/"logs"/f"{key}.uncommitted.{datetime.now():%Y%m%d%H%M%S%f}.jsonl"
                    tail.write_text(log.read())
                    log.truncate(offset)
                log.seek(0, 2)
            base.restore_rng(saved["rng"])
            assert updates == int(agent.model.actor_update_count) == max(0, vstep*env.size-warmup)
            from aux24 import Extra
            extra=Extra(learner,replay,saved,out)
            from train_optim import check_equal
            check_equal(saved['rng'],base.rng_state(),'rng')
            check_equal(saved['learner']['imagination_rng'],learner.imagination_rng,'imagination')
            check_equal(saved['scale'],agent.scale.state_dict(),'scale')
            assert replay.total_rows==saved['replay']['total_rows']
            if not fork:
                assert extra.k==updates==saved['extra20']['k'] and extra.count['seq_slots']==(updates-100000)//16
                v=rd('evidence/latest.json')
                assert v['step']==updates and v['run_id']==RUN
                assert v['policy']==digest(policy_state(agent.model.state_dict(),True))
                check_equal(saved['extra20']['rng'],extra.rng.bit_generator.state,'extra_rng')
                check_equal(saved['simulator'],env.save(),'environment')
                check_equal(saved['collector'],collector.save(),'collector')
                write('evidence/resume'+str(updates)+'.json',dict(run=RUN,step=updates,full_restore=True,policy=v['policy'],count=extra.count))
            else:
                assert updates==100000 and not Path('evidence/latest.json').exists()
            del saved
            print(f"{route} restored {source} at {updates:,} updates", flush=True)
        else:
            if any(log.tell() for log in logs.values()):
                for key,log in logs.items():
                    if log.tell():
                        log.seek(0)
                        (out/'logs'/f'{key}.uncommitted.{datetime.now():%Y%m%d%H%M%S%f}.jsonl').write_text(log.read())
                        log.truncate(0)
            assert route=='common'
            calibration=dict(b_P=B_P)
            warm,online=warm_start(env,agent,collector,replay,spec,logs['episodes'])
            total_agents,vstep,warm_committed=warm['vehicles'],warm['vector_steps'],warm['committed']
            learner=Learner(agent,calibration,spec,online)
            learner.logs=logs
            base.atomic_write_json(out/'configs/warmup.json',warm)
            print(f"{route} warmup 10000, {total_agents=} {warm_committed=} {replay.num_eps=} readout={warm['readout']}",flush=True)
        resolved = out / "configs/resolved.json"
        if not resolved.exists():
            base.atomic_write_json(resolved, dict(**spec, effective_discounts=discounts, precision=precision,
                native_layout=layout, spowl=safety, start_time=base.now_iso(), map_sampling=env.sampling_summary(),
                parent_checkpoint=str(PARENT) if route!='common' else None, runtime=runtime, startup_gpu=base.gpu_snapshot(),
                readout_source="common 10K warmup",calibration=calibration))
        print(f"{route}: reward_discount={discounts['reward']}, cost_discount={discounts['cost']}, "
              f"cost={spec['cost_kind']}, Actor constraint={spec['actor_constraint']}", flush=True)
        clock = perf_counter() - elapsed
        last_clock, last_count = perf_counter(), updates
        signals = {"save": False, "stop": False}
        def on_signal(sig, _frame):
            signals["save"] = True
            signals["stop"] |= sig != signal.SIGUSR1
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
            signal.signal(sig, on_signal)

        def wall():
            return wall_offset+perf_counter()-started

        def boundary():
            base.atomic_write_json(out/'logs/last_boundary.json',dict(step=updates,wall=wall(),checkpoint=overhead,
                evaluation=eval_time,downtime=downtime,time=datetime.now(timezone.utc).timestamp()))

        def counts():
            return dict(wall_seconds=wall(),checkpoint_seconds=overhead,downtime_seconds=downtime,warmup=warm,
                        first_risk=learner.first_risk,pid_post=learner.pid.post_total,calibration_100k=learner.pid.calibration,
                        gradient_updates=updates,new_updates=updates-spec["start_updates"],initial_counts=initial_counts,
                        readout_updates=online.updates if online else 0,readout_seconds=online.seconds if online else 0.,
                        supervision=replay.supervision_summary(),mc=dict(replay.mc),pid_totals=learner.pid.total, vector_steps=vstep, total_world_steps=vstep*env.size,
                        training_world_steps=max(0, vstep*env.size-warmup), agent_transitions=total_agents,
                        training_agent_transitions=training_agents, replay_committed_transitions=collector.total_committed_transitions,
                        replay_total_rows=int(replay.total_rows), warmup_committed=warm_committed,
                        cost_totals=dict(replay.totals), train_seconds=perf_counter()-clock if updates else 0., eval_seconds=eval_time,peak_gpu_bytes=torch.cuda.max_memory_allocated())

        def weights():
            budget_now = learner.pid.readings['d_k']*learner.pid.scale
            return dict(**counts(), run_id=RUN,arm24="P24C",param_names=names(agent),experiment=EXPERIMENT, group=route, readout=online.state_dict() if online else None, route="Global", spec=spec, native_layout=layout, runtime=runtime,
                        effective_discounts=discounts, model=agent.model.state_dict(), scale=agent.scale.state_dict(),
                        learner=learner.state_dict(), last_metrics=metrics,
                        grad_diag=grad, calibration=calibration, pid_readings=learner.pid.readings, cost_limit=budget_now)

        def save_full():
            nonlocal overhead,clock
            t=perf_counter()
            for log in logs.values():
                log.flush()
            obj = dict(**weights(), extra20=extra.state(), optimizer=agent.optim.state_dict(), policy_optimizer=agent.pi_optim.state_dict(),
                       replay=replay.save_state(), simulator=env.save(), collector=collector.save(),
                       rng=base.rng_state(), offsets={k:v.tell() for k,v in logs.items()})
            from rolling import compact
            compact(obj,resume,base.atomic_torch_save)
            if updates in (100016,101008,102000,105008,110000,120000,130000,140000):
                link_once(resume.resolve(),ck/f'resume-{updates:08d}.pt')
            record=dict(run_id=RUN,arm='P24C',step=updates,time=time.time(),path=str(resume.resolve()),policy=digest(policy_state(agent.model.state_dict(),True)),slots=extra.count['seq_slots'],effective=extra.count['seq_effect'],actions=extra.count['seq_action'],rank=extra.count['ranking']-1600)
            write('evidence/latest.json',record)
            write('fast/checkpoints/'+str(updates)+'.json',record)
            if updates in (10000,50000):
                link_once(resume,ck/f'resume-{updates:08d}.pt')
            if updates in (100000,300000):
                link_once(resume,ck/f'resume-{updates:08d}.pt')
                if updates==100000:
                    assert route=='common' and not learner.pid.total['active'] and not learner.first_risk
                    assert learner.pid.calibration['step']==100000
                    PARENT.chmod(0o444)
                    base.atomic_write_json(out/'configs/calibration.json',learner.pid.calibration)
            seconds=perf_counter()-t
            overhead+=seconds
            clock+=seconds
            boundary()

        def save_model():
            nonlocal overhead,clock
            t=perf_counter()
            path = ck / f"step-{updates:08d}.pt"
            snap=weights()
            if path.exists():
                # A process may have exited between the lightweight and full atomic saves.
                # Keep the orphaned file separately and require no conflicting evaluation.
                if (out/'evaluations'/str(updates)/'default_actor.json').exists():
                    raise RuntimeError(f'Evaluation already exists for uncommitted weights: {path}')
                path.rename(path.with_name(f'{path.stem}.uncommitted.{datetime.now():%Y%m%d%H%M%S%f}.pt'))
            base.atomic_torch_save(snap,path)
            seconds=perf_counter()-t
            overhead+=seconds
            clock+=seconds
            snap.update(wall_seconds=wall(),checkpoint_seconds=overhead)
            base.write_jsonl(logs["milestones"],{k:snap[k] for k in ("gradient_updates","new_updates","train_seconds","eval_seconds",
                "total_world_steps","wall_seconds","checkpoint_seconds","replay_committed_transitions","agent_transitions","readout_updates","readout_seconds")})

        if fresh_run and not fork:
            save_model()
            save_full()
            if os.environ['ARM']=='zero':return
            clock=perf_counter()
        elif not fork and updates in (100000,300000):
            link_once(resume,ck/f'resume-{updates:08d}.pt')
            if updates==100000:
                assert route=='common' and learner.pid.calibration['step']==updates
                PARENT.chmod(0o444)
        if updates > target:
            raise ValueError(f"Existing run has passed requested {target}")
        selected = np.ones(env.size, dtype=bool)
        actions = np.zeros((env.size, env.cap, 2), dtype=np.float32)
        print(f"{route}: {updates:,} -> {target:,} formal world steps", flush=True)
        while updates < target:
            due = None
            active = env.active_mask.astype(bool)
            actions.fill(0.)
            actions[active] = policy_actions(agent, env.actor_observations()[active], deterministic=False)
            if not np.isfinite(actions).all() or np.any(np.abs(actions)>1):
                raise FloatingPointError("Invalid sampled native action")
            step = env.step_all_agents(actions, selected)
            vstep += 1
            info = collector.observe_and_commit(env, actions, step, replay, logs["episodes"], vstep*env.size)
            total_agents += int(info["agent_transitions"])
            if replay.pending:
                fresh_n=len(replay.pending)
                fresh_p=sum(x>0 for x in replay.pending)/fresh_n
                fresh_q=sum(replay.pending)/fresh_n
                learner.pid.refresh(replay.pending,updates+1)
                base.write_jsonl(logs["feedback"],dict(**learner.pid.readings,new_vehicles=fresh_n,new_rate=fresh_p,new_q=fresh_q))
            training_agents += int(info["agent_transitions"])
            if spec['event_depth_supervision']:
                data,hist=replay.sample_with_history(env.size,world_step=vstep*env.size)
            else:
                data=replay.sample_updates(env.size,world_step=vstep*env.size)
            batches=base.UpdateBatches(data,replay)
            distances=data['initial_goal_distance'][:,0:1,:,None]
            long=(distances>=100).to(agent.device,non_blocking=True)
            for j in range(env.size):
                report = (updates+1)%2000 == 0 or updates+1 in spec["milestones"]
                outcome = replay.pop_outcome(vstep*env.size,env.size-j)
                batch=batches.sample()
                batch=(*batch,long[j])
                if spec['event_depth_supervision']:
                    online.history=tuple(h[j] for h in hist)
                if updates+1 in (1,5000,10000,50000,100000,100001,150000,200000,250000,300000):
                    base.write_jsonl(logs["samples"],dict(step=updates+1,world_step=env.size*vstep,
                        ids=data['episode'][j,0].cpu().tolist(),times=data['collection_world_step'][j,0].cpu().tolist(),
                        agent_transitions=total_agents,rows=replay.total_rows,position=env.sampling_summary()))
                extra.before(updates,batch)
                stats, gradients = learner.update(batch,updates,outcome=outcome,compute_grad_diag=report)
                extra.after(updates,stats)
                if learner.task_diag is not None:
                    base.write_jsonl(logs["safety_grad"],dict(step=updates+1,**learner.task_diag,**(replay.joint or {})))
                updates += 1
                if updates==100001 or updates%1000==0:
                    weights24=policy_state(agent.model.state_dict(),True)
                    dest=Path('fast/online')/f'{updates}.pt'
                    version=digest(weights24)
                    if dest.exists():assert torch.load(dest,weights_only=False,map_location='cpu')['sha']==version
                    else:save(dest,dict(k=updates,model=weights24,sha=version,run=RUN))
                    print('ONLINE',updates,version[:16],time.ctime(),flush=True)
                    del weights24
                if updates%5000==0:
                    base.write_jsonl(logs["progress"],dict(step=updates,stage=route,time=base.now_iso(),
                        metrics={k:float(v) for k,v in stats.items()},pid=learner.pid.readings,
                        rows=replay.total_rows,train_seconds=perf_counter()-clock))
                if report:
                    metrics = {k:float(v) for k,v in stats.items()}
                    grad = {k:float(v) for k,v in gradients.items() if v is not None}
                    if not np.isfinite([*metrics.values(), *grad.values()]).all():
                        raise FloatingPointError(f"Nonfinite update {updates}")
                if updates in spec["milestones"]:
                    due=updates
                    if j+1 < env.size:
                        save_model()
            assert updates == vstep*env.size-warmup == int(agent.model.actor_update_count)
            if updates % 2000 == 0 or due is not None:
                assert learner.pid.total['n']==updates and len(replay.full)==0
                life = collector.lifecycle_summary(updates)
                base.write_jsonl(logs["training"], dict(**counts(), metrics=metrics, grad_diag=grad,
                    replay_age=replay.age_statistics(), map_sampling=env.sampling_summary(), empirical=learner.pid.readings,captured=learner._wm_update_captured.graph is not None,
                    reward_components={k:v for k,v in life.items() if k.startswith("ddr_")}, gpu=base.gpu_snapshot() if updates%50000==0 else None, timestamp=base.now_iso()))
            if perf_counter()-last_clock >= 30:
                now = perf_counter()
                print(f"{route} {updates:,}/{target:,}, {(updates-last_count)/(now-last_clock):.2f} updates/s", flush=True)
                last_clock, last_count = now, updates
            if updates in spec["milestones"]:
                save_model()
            periodic = due is not None or updates%1000 in (0,8) or updates==100016
            if updates%128==0 or periodic:
                write('heartbeat.json',dict(step=updates,time=time.time(),pid=os.getpid(),run=RUN,slots=extra.count['seq_slots'],effective=extra.count['seq_effect'],actions=extra.count['seq_action'],rank=extra.count['ranking']-1600,seconds=wall(),eta=(140000-updates)*wall()/(updates-100000)))
            if updates>=120000 and Path('evidence/stop.json').exists():
                from control24 import stop
                assert stop(rd('evidence/stop.json'))
                signals['stop']=signals['save']=True
            if extra.arm=='D' and route=='common' and not extra.count['keep_changed']:
                periodic=True
            if periodic or signals["save"] or updates == target:
                if extra.arm=='D' and route=='common' and extra.count['keep_changed'] and not (ck/'before_keep.pt').exists():
                    os.link(resume,ck/'before_keep.pt')
                save_full()
                if updates==100016:
                    print("CHECKPOINT_RELOAD",flush=True)
                    return
                if signals["stop"]:
                    print(f"Paused {route} with full state at {updates:,}", flush=True)
                    return
                signals["save"] = False
        if updates == budget:
            assert online.updates==updates==budget
            assert learner.pid.post_total['n']==max(updates-100000,0)
            if route=='common':
                assert not learner.pid.total['active']
            assert updates-spec['start_updates']==spec['formal_new_updates'][route]
            assert replay.mc["actions"]==replay.mc["completed_actions"]
            assert replay.mc["vehicles"]==replay.mc["completed"]==learner.pid.readings["vehicles"]
            link_once(ck / f"step-{updates:08d}.pt", ck / "final.pt")
            base.atomic_write_json(out / "logs/complete.json", dict(**counts(), route=route,
                lifecycle=collector.lifecycle_summary(updates), map_sampling=env.sampling_summary(),
                episode_cost_histograms={k:dict(v) for k,v in replay.episode_histograms.items()},
                effective_discounts=discounts, final_metrics=metrics, final_gradient=grad, timestamp=base.now_iso()))
        print(f"Finished {route} at {updates:,} formal updates", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--group", choices=("common","D"), required=True)
    p.add_argument("--until", type=int, help="optional resumable formal world-step boundary")
    args = p.parse_args()
    run(args.group, args.until)
