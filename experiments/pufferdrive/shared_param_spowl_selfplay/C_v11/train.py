"""C_v11: exact-clock continuations from one immutable V10 shared checkpoint."""
import dataclasses
from copy import deepcopy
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

import numpy as np
import torch

from cv11_model import create_agent, cv4, policy_actions, Collector, Replay
from imagination import Learner
from readout import OnlineReadout, INITIAL
import cv6_env
from cv6_env import CV6Env


ROOT = Path(__file__).resolve().parent
base = cv4.base
cv6_env.ROOT = ROOT
cv6_env.BUILD = ROOT/'build/native'

def route_spec(route):
    spec=json.loads((ROOT/'configs/experiment.json').read_text())
    spec.update(group=route,mode=spec['modes'][route],actor_constraint=True,route_end=300000,start_updates=250000,
                gamma_goal=spec['goal_discount'],output_classes=93,outcome_supervision=True,
                initialization='shared250',**spec['design'][route])
    spec["milestones"]=spec["milestones"][1:]
    return spec


def restore_agent(agent,spec,saved,initial):
    cal=saved['calibration']
    state=None
    if spec['imagine_h']:
        state=torch.load(INITIAL,weights_only=False,map_location="cpu") if initial else saved['readout']
        assert state['updates']==saved['gradient_updates']-250000
    rd=OnlineReadout(state,agent.device) if state is not None else None
    learner=Learner(agent,cal,spec,rd)
    agent.load(saved)
    agent.optim.load_state_dict(saved["optimizer"])
    agent.pi_optim.load_state_dict(saved["policy_optimizer"])
    agent.scale.load_state_dict(saved["scale"])
    learner.load_state_dict(saved['learner'])
    assert len(learner.pid.window)==2048 and learner.pid.scale==cal['b_P']
    assert learner.route=='I' and agent.branch=='I'
    assert learner.pid.total['n']==saved['gradient_updates']-200000
    return learner


def link_once(source, dst):
    if dst.exists():
        if not os.path.samefile(source, dst):
            raise RuntimeError(f"Existing immutable checkpoint differs from {source}: {dst}")
    else:
        os.link(source, dst)


def run(route, until=None):
    spec = route_spec(route)
    out = ROOT / route
    for sub in ("logs", "configs", "checkpoints"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    warmup = spec["warmup_world_steps"]
    budget = spec["route_end"]
    target = budget if until is None else until
    if target <= 0 or target > budget or target % spec["parallel_envs"]:
        raise ValueError(f"--until must be a multiple of {spec['parallel_envs']} in (0, {budget}]")
    seed = spec["seed"]
    with ExitStack() as stack:
        lock = stack.enter_context((out / "logs/train.lock").open("a+"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (out / "logs/complete.json").is_file():
            print(f"{route} already completed", flush=True)
            return
        precision = base.enforce_strict_fp32(seed, label=f"C_v11/{route}")
        cfg0, _ = cv4.load_spowl_cfg_and_safety(lr=spec["learning_rate"], compile_flag=True, seed=seed)
        env = CV6Env(cfg0.drive_map_dir, cfg0.drive_envs, seed, cfg0.drive_workers, evaluation=False, route="Global")
        stack.callback(env.close)
        if env.pool_info["candidate_maps"] != 10000:
            raise ValueError(f"Unexpected C_v6 training pool {env.pool_info}")
        agent, cfg, safety = create_agent(env.envs[0],route,seed=seed)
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
        ck = out / "checkpoints"
        resume = ck / "resume.pt"
        parent_start = not resume.exists()
        source = ROOT.parent/spec["parent"]
        load_path = source if parent_start else resume
        if parent_start and not load_path.is_file():
            raise FileNotFoundError(load_path)
        initial_counts = {}
        logs = {key: stack.enter_context((out / f"logs/{key}.jsonl").open("a+", buffering=1))
                for key in ("episodes","training","safety_grad","feedback","m1","milestones")}
        updates = vstep = total_agents = training_agents = warm_committed = 0
        elapsed = 0.
        eval_time=0.
        metrics, grad = {}, {}
        if load_path.exists():
            saved = torch.load(load_path, weights_only=False, mmap=True, map_location="cpu")
            expected = spec
            if parent_start:
                assert (saved['experiment'],saved['group'],saved['gradient_updates'])==('C_v10','shared',250000)
                assert saved['effective_discounts']==discounts
                initial_counts={k:deepcopy(saved[k]) for k in ('agent_transitions','training_agent_transitions','replay_committed_transitions','total_world_steps','train_seconds','pid_totals','mc')}
            elif saved["experiment"] != "C_v11" or saved["spec"] != expected or saved["effective_discounts"] != discounts:
                raise ValueError("Resume configuration or effective discounts differ")
            learner=restore_agent(agent,spec,saved,parent_start)
            learner.logs=logs
            calibration=saved['calibration']
            online=learner.online
            replay.restore(saved["replay"])
            env.restore(saved["simulator"])
            collector.restore(saved["collector"])
            updates, vstep = saved["gradient_updates"], saved["vector_steps"]
            total_agents, training_agents = saved["agent_transitions"], saved["training_agent_transitions"]
            warm_committed, elapsed = saved["warmup_committed"], saved["train_seconds"]
            if parent_start:
                elapsed=0.
            else:
                eval_time=saved["eval_seconds"]
                metrics,grad=saved['last_metrics'],saved['grad_diag']
                initial_counts=saved['initial_counts']
            # Preserve uncommitted tail records separately after an interrupted save.
            for key, log in logs.items():
                offset = 0 if parent_start else saved["offsets"][key]
                if log.tell() < offset:
                    raise RuntimeError(f"Missing committed {route}/{key} records")
                if log.tell() > offset:
                    log.seek(offset)
                    tail = out/"logs"/f"{key}.uncommitted.{datetime.now():%Y%m%d%H%M%S%f}.jsonl"
                    tail.write_text(log.read())
                    log.truncate(offset)
                log.seek(0, 2)
            if parent_start:
                initial_counts.update(outcome_counts=dict(replay.counts))
                base.atomic_write_json(out/'configs/calibration.json',calibration)
            base.restore_rng(saved["rng"])
            assert updates == int(agent.model.actor_update_count) == max(0, vstep*env.size-warmup)
            del saved
            print(f"{route} restored {load_path} at {updates:,} updates", flush=True)
        else:
            raise FileNotFoundError(load_path)
        resolved = out / "configs/resolved.json"
        if not resolved.exists():
            base.atomic_write_json(resolved, dict(**spec, effective_discounts=discounts, precision=precision,
                native_layout=layout, spowl=safety, start_time=base.now_iso(), map_sampling=env.sampling_summary(),
                parent_checkpoint=str(source) , runtime=runtime, startup_gpu=base.gpu_snapshot(),
                readout_source=str(INITIAL) if online else None,calibration=calibration))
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

        def counts():
            return dict(gradient_updates=updates,new_updates=updates-spec["start_updates"],initial_counts=initial_counts,
                        readout_updates=online.updates if online else 0,readout_seconds=online.seconds if online else 0.,
                        supervision=replay.supervision_summary(),mc=dict(replay.mc),pid_totals=learner.pid.total, vector_steps=vstep, total_world_steps=vstep*env.size,
                        training_world_steps=max(0, vstep*env.size-warmup), agent_transitions=total_agents,
                        training_agent_transitions=training_agents, replay_committed_transitions=collector.total_committed_transitions,
                        replay_total_rows=int(replay.total_rows), warmup_committed=warm_committed,
                        cost_totals=dict(replay.totals), train_seconds=perf_counter()-clock, eval_seconds=eval_time,peak_gpu_bytes=torch.cuda.max_memory_allocated())

        def weights():
            budget_now = learner.pid.readings['d_k']*learner.pid.scale
            return dict(**counts(), experiment="C_v11", group=route, readout=online.state_dict() if online else None, route="Global", spec=spec, native_layout=layout, runtime=runtime,
                        effective_discounts=discounts, model=agent.model.state_dict(), scale=agent.scale.state_dict(),
                        learner=learner.state_dict(), last_metrics=metrics,
                        grad_diag=grad, calibration=calibration, pid_readings=learner.pid.readings, cost_limit=budget_now)

        def save_full():
            for log in logs.values():
                log.flush()
            obj = dict(**weights(), optimizer=agent.optim.state_dict(), policy_optimizer=agent.pi_optim.state_dict(),
                       replay=replay.save_state(), simulator=env.save(), collector=collector.save(),
                       rng=base.rng_state(), offsets={k:v.tell() for k,v in logs.items()})
            base.atomic_torch_save(obj, resume)

        def save_model():
            path = ck / f"step-{updates:08d}.pt"
            snap=weights()
            base.write_jsonl(logs["milestones"],{k:snap[k] for k in ("gradient_updates","new_updates","train_seconds","eval_seconds",
                "initial_counts","replay_committed_transitions","agent_transitions","readout_updates","readout_seconds")})
            base.atomic_torch_save(snap, path)

        def evaluate_milestone(step):
            nonlocal clock, last_clock, last_count,eval_time
            start=perf_counter()
            result=out/"evaluations"/str(step)/"default_actor.json"
            if not result.exists() or (step==300000 and any(not (ROOT/c/route/str(step)/"default_actor.json").exists() for c in ("fresh","independent"))):
                print(f"{route} {step:,} default_actor evaluation",flush=True)
                subprocess.run([sys.executable,"-B","-u","evaluate.py","--group",route,"--step",str(step)],cwd=ROOT,check=True)
            if not result.is_file():
                raise RuntimeError(f"Missing evaluation {result}")
            duration=perf_counter()-start
            clock+=duration
            eval_time+=duration
            last_clock,last_count=perf_counter(),updates
        for done in spec["milestones"]:
            if done <= updates:
                evaluate_milestone(done)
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
            data=replay.sample_updates(env.size,world_step=vstep*env.size)
            batches=base.UpdateBatches(data,replay)
            distances=data['initial_goal_distance'][:,0:1,:,None]
            long=(distances>=100).to(agent.device,non_blocking=True)
            for j in range(env.size):
                report = (updates+1)%2000 == 0 or updates+1 in spec["milestones"]
                outcome = replay.pop_outcome(vstep*env.size,env.size-j)
                batch=batches.sample()
                batch=(*batch,long[j])
                stats, gradients = learner.update(batch,updates,outcome=outcome,compute_grad_diag=report)
                if learner.task_diag is not None:
                    base.write_jsonl(logs["safety_grad"],dict(step=updates+1,**learner.task_diag,**(replay.joint or {})))
                updates += 1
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
                assert learner.pid.total['n']==updates-200000 and len(replay.full)==0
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
            periodic = due is not None
            if periodic or signals["save"] or updates == target:
                save_full()
                if signals["stop"]:
                    print(f"Paused {route} with full state at {updates:,}", flush=True)
                    return
                signals["save"] = False
                if due is not None:
                    evaluate_milestone(due)
        if updates == budget:
            assert (online is None or online.updates==50000) and updates==300000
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
    p.add_argument("--group", choices=tuple("RDABC"), required=True)
    p.add_argument("--until", type=int, help="optional resumable formal world-step boundary")
    args = p.parse_args()
    run(args.group, args.until)
