"""Pilot11 paired scratch runs. --until uses the original formal world step count."""
import dataclasses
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

from model11 import (ROOT, B_P, create_agent, cv4, policy_actions, Collector, cv12_model,
                     VehicleEnv, Learner, History)
from memory11 import K, Replay
from learner11 import AWMLearner
from C_v11.readout import Readouts, OnlineReadout, _state, NET

base = cv4.base
EXPERIMENT = 'vehicle_v1/pilot_11'


def route_spec(route,seed):
    spec = json.loads((ROOT/'experiment.json').read_text())
    spec.update(group=route, seed=seed, gru=route in 'BD', awm=route in 'CD',
                history_frames=K if route in 'BD' else 1)
    assert spec['experiment']==EXPERIMENT and spec['imagine_h']==spec['horizon']==3
    assert spec['reward_bptt'] and spec['risk_bptt']
    return spec


def fit(ag,rep,spec):
    cfg=spec['readout']
    seed=cfg['seed_base']+spec['seed']
    assert all(cfg[k]==NET[k] for k in ('epochs','batch_size','lr','hidden'))
    start=perf_counter()
    assert rep.total_rows<rep.capacity and not (rep.queue or rep.full or rep.pending)
    f=rep._buffer._storage._storage
    assert rep.num_eps==len(rep.episodes)
    ix=torch.as_tensor(np.concatenate([np.arange(s,s+n-1) for s,n in rep.episodes]),device=f['obs'].device)
    nxt=ix+1
    assert torch.equal(f['episode'][ix],f['episode'][nxt])
    assert len(ix)==rep.total_rows-rep.num_eps
    with torch.no_grad():
        y=(f['reward'][nxt]-f['r_goal'][nxt]).to(ag.device)
        events=(2*(f['native_event'][nxt]!=0).long()+f['terminated'][nxt].long()).to(ag.device)
        ag.model.eval()
        enc=[]
        for b in ix.split(2048):
            obs=rep.warm_obs(f,b) if spec["gru"] else torch.cat([f[k][b] for k in ('obs','condition','task_clock')],-1)
            enc.append(torch.cat((ag.model.encode(obs.to(ag.device),None),f['action'][b+1].to(ag.device)),-1))
        x=torch.cat(enc)
        assert torch.isfinite(y).all() and torch.isfinite(x).all() and (x[:,-3]>.5/90).all()
    rng=np.random.default_rng(seed)
    with torch.random.fork_rng(devices=[ag.device]):
        torch.random.default_generator.manual_seed(seed)
        read=Readouts(x.shape[-1],float(y.mean()),float(y.std())).to(ag.device)
        opt=torch.optim.Adam(read.parameters(),lr=cfg['lr'])
        steps=0
        for ep in range(cfg['epochs']):
            ix=torch.as_tensor(rng.permutation(len(x)),device=ag.device)
            for b in ix.split(cfg['batch_size']):
                mse,ce=read.losses(x[b],y[b],events[b])
                opt.zero_grad(set_to_none=True)
                (mse+ce).backward()
                opt.step()
                steps+=1
        opt.zero_grad(set_to_none=True)
        read.eval().requires_grad_(False)
        info=dict(seed=seed,config=cfg,train_frames=len(x),complete_lives=rep.num_eps,
                  event_counts=torch.bincount(events,minlength=4).tolist(),mu=read.mu,sd=read.sd,
                  offline_updates=steps,last_mse=float(mse.detach()),last_ce=float(ce.detach()),
                  total_seconds=perf_counter()-start)
        return OnlineReadout(_state(read,opt,info),ag.device)



def warm_start(env,agent,collector,replay,spec,log,history):
    assert not agent.optim.state and not agent.pi_optim.state
    assert not replay.total_rows and not int(agent.model.actor_update_count)
    start=perf_counter()
    selected=np.ones(env.size,dtype=bool)
    actions=np.zeros((env.size,env.cap,2),dtype=np.float32)
    total=0
    for tick in range(1,626):
        active=env.active_mask.astype(bool)
        actions.fill(0.)
        actions[active]=np.random.uniform(-1,1,size=(active.sum(),2)).astype(np.float32)
        if history:
            history.pack(env)
        step=env.step_all_agents(actions,selected)
        if history:
            history.advance(actions,step)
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
    assert state['updates']==saved['gradient_updates']
    rd=OnlineReadout(state,agent.device)
    learner=(AWMLearner if spec['awm'] else Learner)(agent,cal,spec,rd)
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


def run(route, seed, until=None, smoke=False):
    spec = route_spec(route,seed)
    path = ROOT / 'runs'
    if smoke:
        path = path / 'smoke'
    out = path / f's{seed}' / route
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
        env = VehicleEnv(cfg0.drive_map_dir, cfg0.drive_envs, seed, cfg0.drive_workers, evaluation=False, route="Global")
        stack.callback(env.close)
        if env.pool_info["candidate_maps"] != 10000:
            raise ValueError(f"Unexpected vehicle training pool {env.pool_info}")
        agent, cfg, safety = create_agent(env.envs[0],spec)
        assert math.isclose(cfg.entropy_coef,spec['entropy_coef'])
        collector=Collector(env)
        history=History(env) if spec['gru'] else None
        replay=(Replay if history else cv12_model.Replay)(cfg,spec['recent_replay_rows'],env.max_steps,spec['mode'])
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
        ck = out / "checkpoints"
        resume = ck / "resume.pt"
        fresh_run=not resume.exists()
        initial_counts={}
        wall_offset=0.
        overhead=0.
        downtime=0.
        logs = {key: stack.enter_context((out / f"logs/{key}.jsonl").open("a+", buffering=1))
                for key in ("episodes","training","safety_grad","feedback","m1","milestones","samples")}
        updates = vstep = total_agents = training_agents = warm_committed = 0
        elapsed = 0.
        eval_time=0.
        metrics, grad = {}, {}
        if not fresh_run:
            source = resume
            saved = torch.load(source, weights_only=False, mmap=True, map_location="cpu")
            if (saved["experiment"]!=EXPERIMENT or saved["group"]!=route or saved["spec"]!=spec
                or saved["effective_discounts"]!=discounts or saved['native_layout']!=layout):
                raise ValueError("Resume configuration or effective discounts differ")
            learner=restore_agent(agent,spec,saved)
            learner.logs=logs
            calibration=saved['calibration']
            online=learner.online
            replay.restore(saved["replay"])
            env.restore(saved["simulator"])
            if history:
                history.frames[:]=saved['history']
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
            if timing.exists():
                timing=json.loads(timing.read_text())
                if timing['step']==updates:
                    wall_offset,overhead,eval_time=timing['wall'],timing['checkpoint'],timing['evaluation']
                    downtime=timing['downtime']+max(0.,datetime.now(timezone.utc).timestamp()-timing['time']-perf_counter()+started)
            # Preserve uncommitted tail records separately after an interrupted save.
            for key, log in logs.items():
                offset = saved["offsets"][key]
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
            del saved
            print(f"{route} restored {source} at {updates:,} updates", flush=True)
        else:
            if any(log.tell() for log in logs.values()):
                for key,log in logs.items():
                    if log.tell():
                        log.seek(0)
                        (out/'logs'/f'{key}.uncommitted.{datetime.now():%Y%m%d%H%M%S%f}.jsonl').write_text(log.read())
                        log.truncate(0)
            calibration=dict(b_P=B_P)
            warm,online=warm_start(env,agent,collector,replay,spec,logs['episodes'],history)
            total_agents,vstep,warm_committed=warm['vehicles'],warm['vector_steps'],warm['committed']
            learner=(AWMLearner if spec['awm'] else Learner)(agent,calibration,spec,online)
            learner.logs=logs
            base.atomic_write_json(out/'configs/warmup.json',warm)
            print(f"{route} warmup 10000, {total_agents=} {warm_committed=} {replay.num_eps=} readout={warm['readout']}",flush=True)
        resolved = out / "configs/resolved.json"
        if not resolved.exists():
            base.atomic_write_json(resolved, dict(**spec, effective_discounts=discounts, precision=precision,
                native_layout=layout, spowl=safety, start_time=base.now_iso(), map_sampling=env.sampling_summary(),
                parent_checkpoint=None, runtime=runtime, startup_gpu=base.gpu_snapshot(),
                readout_source="own 10K warmup",calibration=calibration))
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
            return dict(**counts(), experiment=EXPERIMENT, group=route, readout=online.state_dict() if online else None, route="Global", spec=spec, native_layout=layout, runtime=runtime,
                        effective_discounts=discounts, model=agent.model.state_dict(), scale=agent.scale.state_dict(),
                        learner=learner.state_dict(), last_metrics=metrics,
                        grad_diag=grad, calibration=calibration, pid_readings=learner.pid.readings, cost_limit=budget_now)

        def save_full():
            nonlocal overhead,clock
            t=perf_counter()
            for log in logs.values():
                log.flush()
            obj = dict(**weights(), optimizer=agent.optim.state_dict(), policy_optimizer=agent.pi_optim.state_dict(),
                       replay=replay.save_state(), simulator=env.save(), collector=collector.save(),
                       history=history.frames.copy() if history else None,
                       rng=base.rng_state(), offsets={k:v.tell() for k,v in logs.items()})
            base.atomic_torch_save(obj, resume)
            if updates==100000:
                assert not learner.pid.total['active'] and learner.pid.calibration['step']==updates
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
                if (out/'eval'/str(updates)).exists():
                    raise RuntimeError(f'Evaluation already exists for uncommitted weights: {path}')
                path.rename(path.with_name(f'{path.stem}.uncommitted.{datetime.now():%Y%m%d%H%M%S%f}.pt'))
            base.atomic_torch_save(snap,path)
            seconds=perf_counter()-t
            overhead+=seconds
            clock+=seconds
            snap.update(wall_seconds=wall(),checkpoint_seconds=overhead)
            base.write_jsonl(logs["milestones"],{k:snap[k] for k in ("gradient_updates","new_updates","train_seconds","eval_seconds",
                "total_world_steps","wall_seconds","checkpoint_seconds","replay_committed_transitions","agent_transitions","readout_updates","readout_seconds")})

        if fresh_run:
            save_model()
            save_full()
            clock=perf_counter()
        if updates > target:
            raise ValueError(f"Existing run has passed requested {target}")
        selected = np.ones(env.size, dtype=bool)
        actions = np.zeros((env.size, env.cap, 2), dtype=np.float32)
        print(f"{route}: {updates:,} -> {target:,} formal world steps", flush=True)
        while updates < target:
            active = env.active_mask.astype(bool)
            actions.fill(0.)
            obs = history.pack(env) if history else env.actor_observations()
            actions[active] = policy_actions(agent, obs[active], deterministic=False)
            if not np.isfinite(actions).all() or np.any(np.abs(actions)>1):
                raise FloatingPointError("Invalid sampled native action")
            step = env.step_all_agents(actions, selected)
            if history:
                history.advance(actions,step)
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
            data=replay.sample_updates(env.size,world_step=vstep*env.size)
            batches=base.UpdateBatches(data,replay)
            distances=data['initial_goal_distance'][:,0:1,:,None]
            long=(distances>=100).to(agent.device,non_blocking=True)
            for j in range(env.size):
                report = (smoke and (updates == 0 or updates+1 == target)) or (updates+1)%2000 == 0
                outcome = replay.pop_outcome(vstep*env.size,env.size-j)
                batch=batches.sample()
                batch=(*batch,long[j])
                if updates+1 in (1,5000,10000,50000,100000,100001,150000,200000,250000,300000):
                    base.write_jsonl(logs["samples"],dict(step=updates+1,world_step=env.size*vstep,
                        ids=data['episode'][j,0].cpu().tolist(),times=data['collection_world_step'][j,0].cpu().tolist(),
                        agent_transitions=total_agents,rows=replay.total_rows,position=env.sampling_summary()))
                stats, gradients = learner.update(batch,updates,outcome=outcome,compute_grad_diag=report)
                if learner.task_diag is not None:
                    base.write_jsonl(logs["safety_grad"],dict(step=updates+1,**learner.task_diag,**(replay.joint or {})))
                updates += 1
                if report:
                    metrics = {k:float(v) for k,v in stats.items()}
                    grad = {k:float(v) for k,v in gradients.items() if v is not None}
                    if not np.isfinite([*metrics.values(), *grad.values()]).all():
                        raise FloatingPointError(f"Nonfinite update {updates}")
            assert updates == vstep*env.size-warmup == int(agent.model.actor_update_count)
            due = updates in spec['milestones'] or updates == target
            if updates % 2000 == 0 or due:
                assert learner.pid.total['n']==updates and len(replay.full)==0
                life = collector.lifecycle_summary(updates)
                base.write_jsonl(logs["training"], dict(**counts(), metrics=metrics, grad_diag=grad,
                    replay_age=replay.age_statistics(), map_sampling=env.sampling_summary(), empirical=learner.pid.readings,captured=learner._wm_update_captured.graph is not None,
                    reward_components={k:v for k,v in life.items() if k.startswith("ddr_")}, gpu=base.gpu_snapshot() if updates%50000==0 else None, timestamp=base.now_iso()))
            if perf_counter()-last_clock >= 30:
                now = perf_counter()
                print(f"{route} {updates:,}/{target:,}, {(updates-last_count)/(now-last_clock):.2f} updates/s", flush=True)
                last_clock, last_count = now, updates
            if due:
                save_model()
            if due or signals["save"] or updates % 10000 == 0:
                save_full()
                if signals["stop"]:
                    print(f"Paused {route} with full state at {updates:,}", flush=True)
                    return
                signals["save"] = False
        if updates == budget:
            assert online.updates==updates==budget
            assert learner.pid.post_total['n']==max(updates-100000,0)
            assert updates==spec['route_end']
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
    p.add_argument("--group", choices=list("ABCD"), required=True)
    p.add_argument("--until", type=int, help="optional resumable formal world-step boundary")
    p.add_argument("--seed", type=int, choices=(1,2,3), default=1)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    run(args.group, args.seed, args.until, args.smoke)
