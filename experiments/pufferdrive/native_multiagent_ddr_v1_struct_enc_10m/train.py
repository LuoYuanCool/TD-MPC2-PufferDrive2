"""One native target step and one original TD-MPC2 update per training step."""
import argparse
import json
import os
import signal
import subprocess
import sys
from time import perf_counter

from structured_agent import (CK, FLAT, FULL_STEPS, MILESTONES, RESUME, ROOT, SOURCE,
                              VERSION, DenseBatch, atomic_json, check_shapes, configuration,
                              initialize, layout_for_loading, layout_of, load, make_agent, np, read, torch)
from offline_common import (evaluate, restore_agent, restore_rng, rng_state, state_dict)
from training import Collector
from replay_mix import UpdateBatches
from trainer.pufferdrive import BatchedReplay, atomic_save, write_jsonl


def weights_path(step):
    return CK / f"step-{step:08d}.pt"


def evaluation(step, policy):
    initialize()
    cfg, _ = configuration()
    saved = load(weights_path(step))
    if (saved["version"], saved["step"], saved["updates"]) != (VERSION, step, step):
        raise ValueError("Invalid validation checkpoint")
    agent = make_agent(cfg, layout_for_loading(saved["native_layout"]), training=False)
    agent.load(saved)
    evaluate(ROOT, agent, cfg, None, f"{policy}-{step:08d}", "ego_steps", step,
             "MPPI" if policy == "mppi" else "Actor-only")
    from struct_results import save_curve
    save_curve()


def validation_process(step, policy):
    path = ROOT / "evaluations" / f"{policy}-{step:08d}.json"
    if not path.exists():
        subprocess.run([sys.executable, "-u", str(ROOT/"train.py"), "--evaluate", str(step), policy], check=True)
    record = read(path)
    if record["evaluation_seed"] != 20261119 or record["metrics"]["outside_scenarios"] != 224:
        raise ValueError(f"Unexpected validation protocol in {path}")


def verify_first_adam_step(agent):
    enc = agent.model._encoder["state"]
    receipt = {}
    for name, block in enc.named_children():
        params = list(block.parameters())
        states = [agent.optim.state[p] for p in params]
        if not all(float(s["step"]) == 1 for s in states):
            raise RuntimeError(f"Adam did not update all parameters of {name}")
        moment = max(float(s["exp_avg_sq"].max()) for s in states)
        if not np.isfinite(moment) or moment <= 0:
            raise RuntimeError(f"No finite nonzero encoder gradient in {name}")
        receipt[name] = dict(parameters=sum(p.numel() for p in params), max_exp_avg_sq=moment)
    atomic_json(ROOT/"logs/encoder-first-update.json", receipt)


def train():
    complete = ROOT / "logs/complete.json"
    if complete.exists():
        return True
    initialize()
    cfg, values = configuration()
    env = DenseBatch(cfg.drive_map_dir, cfg.drive_envs, cfg.seed, cfg.drive_workers)
    logs = {}
    try:
        if (env.size, cfg.steps, cfg.seed, cfg.buffer_size, cfg.horizon, cfg.drive_eval_seed,
                env.width, cfg.drive_num_maps) != (16, 10_000_000, 1, 1_000_000, 3, 20261119,
                                                    cfg.obs_shape["state"][0], 10000):
            raise ValueError("Unexpected training settings")
        driver = env.envs[0]
        geometry = layout_of(driver)
        agent = make_agent(cfg, driver, training=True)
        if agent.discount != .95:
            raise ValueError("Unexpected native discount")
        reference = read(SOURCE)
        record = dict(source=str(SOURCE), tdmpc2=values, milestones=MILESTONES,
                      full_resume_steps=sorted(FULL_STEPS), native_layout=geometry,
                      reference_encoder="P1 policy.encode_observations through shared_embedding and ReLU",
                      latent_projection="Original NormedLinear(256,512), LayerNorm, SimNorm(8)",
                      target_initialization="TD-MPC2 from scratch; no pretrained encoder or policy",
                      ppo_checkpoint=reference["ppo_weights"], original_ddr_parameters=reference["original_ddr_parameters"],
                      components=list(env.columns), planner_train_cudagraphs=False,
                      planner_validation="original native eval in its own CUDA process", gpu=torch.cuda.get_device_name())
        atomic_json(ROOT/"configs/resolved.json", record)
        atomic_json(ROOT/"configs/validation-map-ids.json", read(FLAT/"configs/validation-map-ids.json"))
        receipt_path = ROOT/"logs/encoder-startup.json"
        if not receipt_path.exists():
            receipt = check_shapes(agent, cfg, env.obs)
            atomic_json(receipt_path, receipt)
            print("Encoder " + json.dumps(receipt), flush=True)

        buffer = BatchedReplay(cfg)
        collector = Collector(env)
        step = updates = 0
        elapsed_before = eval_seconds = 0.
        metrics = {}
        for key in ("training", "episodes"):
            logs[key] = (ROOT/"logs"/(key+".jsonl")).open("a+", buffering=1)
        if RESUME.exists():
            s = load(RESUME)
            if s["version"] != VERSION or s["native_layout"] != geometry:
                raise ValueError("Incompatible rolling checkpoint")
            restore_agent(agent, s)
            if s["episodes"]:
                buffer.restore(s)
            agent.plan_mean.copy_(s["plan_mean"])
            agent._prev_mean.copy_(s["single_plan_mean"])
            env.restore(s["simulator"])
            collector.trips.__dict__.update(s["collector"]["trips"])
            for k, v in s["collector"]["arrays"].items():
                setattr(collector, k, v)
            step, updates = s["step"], s["updates"]
            elapsed_before, eval_seconds = s["elapsed_seconds"], s["eval_seconds"]
            if env.measured_steps != step or (step >= cfg.seed_steps and updates != step):
                raise ValueError("Incomplete training progress in checkpoint")
            restore_rng(s["rng"])
            for key, stream in logs.items():
                offset = s["log_offsets"][key]
                if stream.tell() < offset:
                    raise ValueError(f"Missing committed {key} rows")
                stream.truncate(offset)
                stream.seek(0, 2)
            del s
            print(f"Restored all 16 lanes, LSTMs, DDR, MPPI, Replay and Adam at {step:,}", flush=True)
        elif any(f.tell() for f in logs.values()):
            # No full checkpoint exists before 2M. Preserve abandoned logs on recovery.
            for key, stream in list(logs.items()):
                path = ROOT/"logs"/(key+".jsonl")
                stream.close()
                if path.stat().st_size:
                    path.rename(path.with_name(f"{key}-interrupted-{path.stat().st_mtime_ns}.jsonl"))
                logs[key] = path.open("a+", buffering=1)
        pending = {"save": False, "stop": False}

        def request(sig, _):
            pending["save"] = True
            pending["stop"] |= sig != signal.SIGUSR1

        for sig in (signal.SIGUSR1, signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, request)
        start = perf_counter() - elapsed_before

        def full_checkpoint():
            for stream in logs.values():
                stream.flush()
            state = dict(**state_dict(agent), version=VERSION, native_layout=geometry, step=step, updates=updates,
                         elapsed_seconds=perf_counter()-start, eval_seconds=eval_seconds,
                         episodes=buffer.num_eps, episode_boundaries=list(buffer.episodes),
                         total_replay_rows=buffer.total_rows, buffer=buffer._buffer.state_dict() if buffer.num_eps else None,
                         simulator=env.save(), plan_mean=agent.plan_mean.cpu(), single_plan_mean=agent._prev_mean.cpu(),
                         collector=dict(trips=vars(collector.trips),
                                        arrays={k:v for k,v in vars(collector).items() if k!="trips"}),
                         rng=rng_state(), log_offsets={k:f.tell() for k,f in logs.items()})
            atomic_save(state, RESUME)
            print(f"Rolling resume saved at {step:,}", flush=True)

        def validate_at(mark, policy="mppi"):
            nonlocal eval_seconds
            before = perf_counter()
            try:
                validation_process(mark, policy)
            except Exception:
                # Keep training resumable if the independent evaluator fails, even
                # at a milestone that ordinarily needs just a lightweight model.
                full_checkpoint()
                raise
            finally:
                eval_seconds += perf_counter() - before

        # Complete any evaluation interrupted just after committing a full checkpoint.
        for mark in MILESTONES:
            if mark <= step:
                validate_at(mark)
        slots = np.arange(env.size)
        last = perf_counter()
        last_step = step
        last_sum = env.component_sum.copy()
        while step < cfg.steps:
            count = env.size
            if step < cfg.seed_steps:
                count = min(count, 8, cfg.seed_steps-step)
                actions = env.rng.uniform(-1, 1, (env.size, 2)).astype(np.float32)
            else:
                # seed_steps=1000 leaves an 8-slot tail before each aligned milestone.
                mark = next(x for x in MILESTONES if x > step)
                boundary = min(mark, ((step//cfg.drive_checkpoint_freq)+1)*cfg.drive_checkpoint_freq)
                count = min(count, boundary-step)
                actions = agent.act_batch(env.obs, collector.trips.length==0, active=count)
            step += count
            collector.append(env, actions, slots<count, buffer, logs["episodes"], step)
            if step >= cfg.seed_steps:
                while updates < step:
                    n = min(32, step-updates)
                    batches = UpdateBatches(buffer.sample_updates(n), buffer)
                    for i in range(n):
                        metrics = agent.update(batches)
                        if updates == 0 and i == 0:
                            verify_first_adam_step(agent)
                    updates += n
            if env.measured_steps != step:
                raise RuntimeError("DDR and target transition counts differ")
            now = perf_counter()
            if now-last >= 30 or step in MILESTONES or step in (8, cfg.seed_steps) or pending["save"]:
                means = (env.component_sum-last_sum)/(step-last_step)
                row = dict(ego_steps=step, updates=updates, elapsed_seconds=now-start, eval_seconds=eval_seconds,
                           sps=(step-last_step)/max(now-last,1e-9), online_episodes=buffer.num_eps,
                           ppo_background_actions=env.bg_actions, ddr_components=dict(zip(env.columns, means)))
                write_jsonl(logs["training"], dict(**row, **metrics))
                print(f"{step:,}/{cfg.steps:,} target steps | {updates:,} updates | {row['sps']:.1f} target SPS", flush=True)
                last, last_step, last_sum = now, step, env.component_sum.copy()
            if step in MILESTONES:
                old = weights_path(step)
                atomic_save(dict(model=agent.model.state_dict(), version=VERSION, native_layout=geometry,
                                 step=step, updates=updates, gamma=agent.discount), old)
                # A recovered pre-milestone run can produce a different weight file.
                # Re-evaluate it even if an earlier attempt left an evaluation here.
                for policy in (("mppi","actor") if step==cfg.steps else ("mppi",)):
                    (ROOT/"evaluations"/f"{policy}-{step:08d}.json").unlink(missing_ok=True)
                if step == cfg.steps:
                    tmp = CK/"final.link.tmp"
                    tmp.unlink(missing_ok=True)
                    os.link(old, tmp)
                    tmp.replace(CK/"final.pt")
            if step in FULL_STEPS or pending["save"]:
                full_checkpoint()
                pending["save"] = False
                if pending["stop"]:
                    return False
            if step in MILESTONES:
                validate_at(step)
                last = perf_counter()
        validate_at(cfg.steps, "actor")
        elapsed = perf_counter()-start
        if not step == updates == env.measured_steps == 10_000_000:
            raise RuntimeError("Incomplete target-step/update budget")
        atomic_json(complete, dict(ego_steps=step, updates=updates, measured_steps=env.measured_steps,
                    elapsed_seconds=elapsed, training_and_saving_seconds=elapsed-eval_seconds,
                    evaluation_seconds=eval_seconds, episodes=buffer.num_eps,
                    component_means=dict(zip(env.columns, env.component_sum/step)),
                    checkpoint=str(CK/"final.pt"), resume=str(RESUME)))
        return True
    finally:
        for stream in logs.values():
            stream.close()
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluate", nargs=2, metavar=("STEP", "POLICY"))
    args = parser.parse_args()
    if args.evaluate:
        step, policy = args.evaluate
        if int(step) not in MILESTONES or policy not in ("mppi","actor"):
            parser.error("Unknown milestone or control policy")
        evaluation(int(step), policy)
    else:
        sys.exit(0 if train() else 75)
