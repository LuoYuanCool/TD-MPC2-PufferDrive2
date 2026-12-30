"""Pilot13-C only. Fork Pilot12-D at the common full 200K snapshot."""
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

from model13 import create_agent, extend_parent, Replay, ROOT
from model11 import B_P, cv4, policy_actions, Collector, cv12_model, VehicleEnv
from C_v11.readout import OnlineReadout
from learner13 import Learner13

PARENT = ROOT.parent/'pilot_01/D/checkpoints/resume-00200000.pt'
base = cv4.base
EXPERIMENT = 'vehicle_v1/pilot_13'


def restore_agent(agent,spec,saved):
    cal=saved['calibration']
    assert cal['b_P']==B_P
    state=saved['readout']
    assert state['updates']==saved['gradient_updates']
    rd=OnlineReadout(state,agent.device)
    learner=Learner13(agent,cal,spec,rd)
    if saved['experiment'] != EXPERIMENT:
        extend_parent(agent,saved)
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


def run(smoke=False):
    route='C'
    spec = json.loads((ROOT/'experiment.json').read_text())
    assert spec['group']==route and spec['imagine_h']==3 and spec['reward_bptt'] and spec['risk_bptt']
    assert spec['experiment'] == EXPERIMENT and spec['seed']==1
    out = ROOT/'runs'/('check' if smoke else 's1/C')
    for sub in ("logs", "configs", "checkpoints"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    warmup = spec["warmup_world_steps"]
    budget = 200032 if smoke else spec["route_end"]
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
        replay=Replay(cfg,spec['recent_replay_rows'],env.max_steps,spec['mode'])
        replay.first_events=[]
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
        source = PARENT if fresh_run else resume
        saved = torch.load(source, weights_only=False, mmap=True, map_location="cpu")
        if fresh_run:
            assert (saved["experiment"], saved["group"], saved["gradient_updates"]) == (
                "vehicle_v1/pilot_01", "D", spec["start_updates"])
            assert saved["vector_steps"] == 13125 and saved["replay"]["total_rows"] == 958110
        elif saved["experiment"]!=EXPERIMENT or saved["group"]!=route or saved["spec"]!=spec:
            raise ValueError("Resume configuration differs")
        if saved["effective_discounts"]!=discounts or saved["native_layout"]!=layout:
            raise ValueError("Discounts or native layout differ")
        wall_offset=0.
        overhead=0.
        downtime=0.
        logs = {key: stack.enter_context((out / f"logs/{key}.jsonl").open("a+", buffering=1))
                for key in ("episodes","training","safety_grad","feedback","m1","milestones","samples","windows","events")}
        learner=restore_agent(agent,spec,saved)
        learner.logs=logs
        calibration=saved['calibration']
        online=learner.online
        replay.restore(saved["replay"])
        env.restore(saved["simulator"])
        collector.restore(saved["collector"])
        updates, vstep = saved["gradient_updates"], saved["vector_steps"]
        total_agents, training_agents = saved["agent_transitions"], saved["training_agent_transitions"]
        warm_committed, warm = saved['warmup_committed'], saved['warmup']
        metrics,grad=saved['last_metrics'],saved['grad_diag']
        elapsed = eval_time = 0.
        if fresh_run:
            initial_counts={k:saved[k] for k in saved["initial_counts"]}
        else:
            elapsed,eval_time=saved["train_seconds"],saved["eval_seconds"]
            initial_counts=saved['initial_counts']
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
            offset = 0 if fresh_run else saved["offsets"][key]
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
        resolved = out / "configs/resolved.json"
        if not resolved.exists():
            base.atomic_write_json(resolved, dict(**spec, effective_discounts=discounts, precision=precision,
                native_layout=layout, spowl=safety, start_time=base.now_iso(), map_sampling=env.sampling_summary(),
                parent_checkpoint=str(PARENT), runtime=runtime, startup_gpu=base.gpu_snapshot(),
                readout_source="inherited 200K",calibration=calibration))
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
                        readout_updates=online.updates,readout_seconds=online.seconds,
                        supervision=replay.supervision_summary(),mc=dict(replay.mc),pid_totals=learner.pid.total, vector_steps=vstep, total_world_steps=vstep*env.size,
                        training_world_steps=max(0, vstep*env.size-warmup), agent_transitions=total_agents,
                        training_agent_transitions=training_agents, replay_committed_transitions=collector.total_committed_transitions,
                        replay_total_rows=int(replay.total_rows), warmup_committed=warm_committed,
                        cost_totals=dict(replay.totals), train_seconds=perf_counter()-clock if updates else 0., eval_seconds=eval_time,peak_gpu_bytes=torch.cuda.max_memory_allocated())

        def weights():
            budget_now = learner.pid.readings['d_k']*learner.pid.scale
            return dict(**counts(), experiment=EXPERIMENT, group=route, readout=online.state_dict(), route="Global", spec=spec, native_layout=layout, runtime=runtime,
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
                       rng=base.rng_state(), offsets={k:v.tell() for k,v in logs.items()})
            base.atomic_torch_save(obj, resume)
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

        selected = np.ones(env.size, dtype=bool)
        actions = np.zeros((env.size, env.cap, 2), dtype=np.float32)
        print(f"{route}: {updates:,} -> {budget:,} formal world steps", flush=True)
        while updates < budget:
            active = env.active_mask.astype(bool)
            actions.fill(0.)
            obs = env.actor_observations()
            actions[active] = policy_actions(agent, obs[active], deterministic=False)
            if not np.isfinite(actions).all() or np.any(np.abs(actions)>1):
                raise FloatingPointError("Invalid sampled native action")
            step = env.step_all_agents(actions, selected)
            vstep += 1
            info = collector.observe_and_commit(env, actions, step, replay, logs["episodes"], vstep*env.size)
            if replay.first_events:
                base.write_jsonl(logs['events'],dict(step=vstep*env.size-warmup, codes=replay.first_events))
                replay.first_events.clear()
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
            saved_mid=False
            distances=data['initial_goal_distance'][:,0:1,:,None]
            long=(distances>=100).to(agent.device,non_blocking=True)
            for j in range(env.size):
                report = (updates+1)%2000 == 0 or (updates+1)%5000 == 0 or (smoke and j==15)
                outcome = replay.pop_outcome(vstep*env.size,env.size-j)
                batch=batches.sample()
                batch=(*batch,long[j])
                if updates+1 in (250000,300000):
                    base.write_jsonl(logs["samples"],dict(step=updates+1,world_step=env.size*vstep,
                        ids=data['episode'][j,0].cpu().tolist(),times=data['collection_world_step'][j,0].cpu().tolist(),
                        agent_transitions=total_agents,rows=replay.total_rows,position=env.sampling_summary()))
                if smoke and updates == 200000:
                    from check13 import inspect_batch
                    inspect_batch(agent,learner,replay,batch,data[j],source)
                stats, gradients = learner.update(batch,updates,outcome=outcome,compute_grad_diag=report)
                if learner.task_diag is not None:
                    base.write_jsonl(logs["safety_grad"],dict(step=updates+1,**learner.task_diag,**(replay.joint or {})))
                updates += 1
                if report:
                    metrics = {k:float(v) for k,v in stats.items()}
                    metrics['sat_accel'], metrics['sat_steer'] = learner.saturation.tolist()
                    grad = {k:float(v) for k,v in gradients.items() if v is not None}
                    if not np.isfinite([*metrics.values(), *grad.values()]).all():
                        raise FloatingPointError(f"Nonfinite update {updates}")
                if smoke and updates == 200032:
                    from check13 import compare_paths
                    compare_paths(learner,batch,initial=False)
                if updates % 5000 == 0:
                    base.write_jsonl(logs["windows"],dict(step=updates, seconds=perf_counter()-clock,
                        peak_gib=torch.cuda.max_memory_allocated()/2**30,metrics=metrics))
                if updates in spec['milestones'] and j+1 < env.size:
                    save_model()
                    saved_mid=True
            assert updates == vstep*env.size-warmup == int(agent.model.actor_update_count)
            due = updates in spec['milestones'] or updates == budget
            if updates % 2000 == 0 or due:
                assert learner.pid.total['n']==updates and len(replay.full)==0
                life = collector.lifecycle_summary(updates)
                base.write_jsonl(logs["training"], dict(**counts(), metrics=metrics, grad_diag=grad,
                    replay_age=replay.age_statistics(), map_sampling=env.sampling_summary(), empirical=learner.pid.readings,captured=learner._wm_update_captured.graph is not None,
                    reward_components={k:v for k,v in life.items() if k.startswith("ddr_")}, gpu=base.gpu_snapshot() if updates%50000==0 else None, timestamp=base.now_iso()))
            if perf_counter()-last_clock >= 30:
                now = perf_counter()
                print(f"{route} {updates:,}/{budget:,}, {(updates-last_count)/(now-last_clock):.2f} updates/s", flush=True)
                last_clock, last_count = now, updates
            if due:
                save_model()
            if due or saved_mid or signals['save'] or (smoke and updates==200016):
                save_full()
                if smoke and updates==200016:
                    print("smoke: saved full state, reload in second process")
                    return
                if signals["stop"]:
                    print(f"Paused {route} with full state at {updates:,}", flush=True)
                    return
                signals["save"] = False
        if updates == budget:
            assert online.updates==updates==budget
            assert learner.pid.post_total['n']==max(updates-100000,0)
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
    p.add_argument("--smoke",action="store_true")
    run(p.parse_args().smoke)


