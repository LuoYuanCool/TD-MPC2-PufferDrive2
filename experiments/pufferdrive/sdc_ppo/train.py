"""Run the isolated 20k smoke check or the 10M SDC-PPO baseline."""

import argparse
import json
import random
import time

import numpy as np
import torch

from policy import GaussianPolicy, update
from protocol import HERE, ordered, read, reference, summarize, validate, write_csv, write_json
from rollout import Collector


def save_pt(path, payload):
    temp = path.with_suffix(".tmp")
    torch.save(payload, temp)
    temp.replace(path)


def evaluation_at(model, step, ev, ids, baseline, milestones, outdir):
    path = outdir / "evaluations" / f"step-{step:08d}.json"
    if not path.exists():
        validate(model, ev, ids, baseline, step, outdir)
    curve = []
    for count in milestones:
        if count > step:
            break
        measured = read(outdir / "evaluations" / f"step-{count:08d}.json")
        assert measured["env_steps"] == count and measured["episodes"] == 256
        stats = summarize(ordered(measured["scenarios"], ids))
        curve.append(
            {
                "env_steps": count,
                "scenes": 256,
                "outside_scenes": stats["outside_success_rate"]["n"],
                **{name: v["mean"] for name, v in stats.items()},
                **{name + "_count": v["count"] for name, v in stats.items() if "count" in v},
            }
        )
    write_csv(outdir / "learning_curve.csv", curve)


def train(mode):
    cfg = read(HERE / "config.json")
    smoke = mode == "smoke"
    outdir = HERE / "smoke" if smoke else HERE
    milestones = [cfg["smoke_steps"]] if smoke else cfg["milestones"]
    budget = cfg["smoke_steps"] if smoke else cfg["steps"]
    if milestones[-1] != budget or any(s % cfg["train_envs"] for s in milestones):
        raise ValueError("Requested milestones must have whole native SDC batches")
    if not smoke:
        proof = read(HERE / "smoke" / "passed.json")
        if not proof["passed"] or proof["env_steps"] != cfg["smoke_steps"] or proof["config"] != cfg:
            raise RuntimeError("The requested smoke check has not passed for this configuration")
    native, ev, ids, baseline = reference(cfg)
    for name in ("logs", "checkpoints", "evaluations"):
        (outdir / name).mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    torch.cuda.manual_seed(cfg["seed"])
    torch.set_float32_matmul_precision("high")
    model = GaussianPolicy(cfg["hidden_size"], cfg["initial_log_std"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"], eps=cfg["adam_eps"])
    run_spec = {
        "mode": mode,
        "budget": budget,
        "config": cfg,
        "adapter": native["drive_adapter_version"],
        "training_directory": native["drive_map_dir"],
        "validation_directory": ev.drive_validation_dir,
        "eval_workers": ev.drive_workers,
        "eval_envs": ev.drive_envs,
        "eval_seed": ev.drive_eval_seed,
        "validation_map_ids": ids,
        "gpu": torch.cuda.get_device_name(device),
    }
    spec_path = outdir / "run_config.json"
    if spec_path.exists() and read(spec_path) != run_spec:
        raise ValueError(f"Existing output has a different configuration: {outdir}")
    write_json(spec_path, run_spec)

    step, rollouts, elapsed, offset = 0, 0, 0.0, 0
    latest = outdir / "checkpoints/latest.pt"
    state = None
    if latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=False)
        if state["spec"] != run_spec:
            raise ValueError("Checkpoint configuration mismatch")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        step, rollouts, elapsed, offset = (
            state[k] for k in ("env_steps", "rollouts", "elapsed_seconds", "log_bytes")
        )
    collector = Collector(cfg, native, state["collector"] if state else None)
    if state:
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"], device)
        del state
    start = time.monotonic() - elapsed
    train_log = outdir / "logs/updates.jsonl"
    with train_log.open("a+b") as log:
        if log.tell() < offset:
            raise ValueError("Training log is shorter than its checkpoint offset")
        log.truncate(offset)
        print(
            f"{mode}: step {step:,}/{budget:,}; {cfg['train_envs']} native SDCs; {run_spec['gpu']}",
            flush=True,
        )

        def milestone():
            path = outdir / "checkpoints" / f"step-{step:08d}.pt"
            if not path.exists():
                save_pt(
                    path,
                    {"model": model.state_dict(), "env_steps": step, "rollouts": rollouts, "spec": run_spec},
                )
            evaluation_at(model, step, ev, ids, baseline, milestones, outdir)

        try:
            if step in milestones:
                milestone()
            while step < budget:
                before = step
                until = next(s for s in milestones if s > step)
                horizon = min(cfg["rollout_length"], (until - step) // cfg["train_envs"])
                batch, rollout_stats = collector.collect(model, horizon, cfg)
                lr = cfg["learning_rate"] * (1 - step / budget)
                for group in optimizer.param_groups:
                    group["lr"] = lr
                losses = update(model, optimizer, batch, cfg)
                step += len(batch[0])
                rollouts += 1
                elapsed = time.monotonic() - start
                if collector.audit["training_transitions"] != step:
                    raise AssertionError("PPO batch size and native environment-step count disagree")
                record = {
                    "env_steps": step,
                    "rollout": rollouts,
                    "elapsed_seconds": elapsed,
                    "lr": lr,
                    "native_episodes": collector.audit["native_episodes_checked"],
                    **rollout_stats,
                    **losses,
                }
                log.write((json.dumps(record, allow_nan=False) + "\n").encode())
                log.flush()
                if rollouts % 25 == 0 or step in milestones:
                    print(
                        f"{step:,}/{budget:,} native steps | {step / elapsed:,.0f} SPS | "
                        f"{collector.audit['native_episodes_checked']:,} episodes",
                        flush=True,
                    )
                if step in milestones or step // cfg["resume_interval"] != before // cfg["resume_interval"]:
                    save_pt(
                        latest,
                        {
                            "model": model.state_dict(),
                            "optimizer": optimizer.state_dict(),
                            "spec": run_spec,
                            "env_steps": step,
                            "rollouts": rollouts,
                            "elapsed_seconds": elapsed,
                            "log_bytes": log.tell(),
                            "torch_rng": torch.get_rng_state(),
                            "cuda_rng": torch.cuda.get_rng_state(device),
                            "collector": collector.state(),
                        },
                    )
                if step in milestones:
                    milestone()
            audit = dict(collector.audit)
            check_obs = torch.as_tensor(collector.env.obs, device=device)
            with torch.inference_mode():
                first = model.deterministic(check_obs)
                deterministic = torch.equal(first, model.deterministic(check_obs))
            if not (
                deterministic and audit["native_episodes_checked"] and audit["training_transitions"] == budget
            ):
                raise ValueError("Incomplete native rollout or nondeterministic evaluation policy")
            summary = {
                "env_steps": step,
                "rollouts": rollouts,
                "elapsed_seconds": elapsed,
                "audit": audit,
                "observation_dim": 1121,
                "action_dim": 2,
                "reward": "native",
                "evaluation_policy_deterministic": deterministic,
                "validated_scenarios": len(ids),
            }
            if smoke:
                write_json(outdir / "passed.json", dict(summary, passed=True, config=cfg))
            else:
                write_json(outdir / "logs/training-complete.json", summary)
        finally:
            collector.env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("smoke", "formal"))
    train(parser.parse_args().mode)
