"""Fresh 50M native SDC-PPO using the archived PPO collector, objective and validation."""

import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent / "sdc_ppo"))
from policy import GaussianPolicy, update
from protocol import read, reference, validate, write_json
from rollout import Collector
from trainer.pufferdrive import atomic_save


@torch.no_grad()
def action_statistics(model, batch, threshold):
    observations, pre_tanh = batch[:2]
    deterministic = model.deterministic(observations)
    sampled = pre_tanh.tanh()
    fields = {
        "policy_gaussian_std": model.log_std.clamp(-5, 2).exp(),
        "sample_action_std": sampled.std(dim=0, unbiased=False),
        "det_action_mean": deterministic.mean(dim=0),
        "det_lower_fraction": (deterministic <= -threshold).float().mean(dim=0),
        "det_upper_fraction": (deterministic >= threshold).float().mean(dim=0),
        "sample_lower_fraction": (sampled <= -threshold).float().mean(dim=0),
        "sample_upper_fraction": (sampled >= threshold).float().mean(dim=0),
    }
    values = torch.stack(list(fields.values())).tolist()
    return {
        f"{name}_{axis}": pair[i]
        for name, pair in zip(fields, values)
        for i, axis in enumerate(("longitudinal", "steering"))
    }


def run():
    settings = read(OUT / "config.json")
    original = read(OUT / settings["source_ppo_config"])
    native, ev, ids, baseline = reference(original)
    cfg = dict(original, steps=settings["steps"], milestones=settings["milestones"])
    budget, milestones = cfg["steps"], cfg["milestones"]
    for name in ("logs", "checkpoints", "evaluations"):
        (OUT / name).mkdir(exist_ok=True)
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
    spec = {
        "experiment": settings["experiment"],
        "initialization": "fresh_seed_1",
        "config": cfg,
        "lr_schedule": settings["lr_schedule"],
        "action_limit_threshold": settings["action_limit_threshold"],
        "adapter": native["drive_adapter_version"],
        "train_map_dir": native["drive_map_dir"],
        "validation_dir": ev.drive_validation_dir,
        "eval_seed": ev.drive_eval_seed,
        "validation_map_ids": ids,
        "gpu": torch.cuda.get_device_name(device),
    }
    path = OUT / "run_config.json"
    if path.exists() and read(path) != spec:
        raise ValueError("The local scratch run was configured differently")
    write_json(path, spec)
    latest = OUT / "checkpoints/latest.pt"
    step, rollouts, elapsed, offset = 0, 0, 0.0, 0
    state = None
    if latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=False)
        if state["spec"] != spec:
            raise ValueError("Resume checkpoint is from a different experiment")
        step, rollouts, elapsed, offset = (
            state[k] for k in ("env_steps", "rollouts", "elapsed_seconds", "log_bytes")
        )
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
    collector = Collector(cfg, native, state["collector"] if state else None)
    if state:
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"], device)
        del state
    start = time.monotonic() - elapsed
    print(
        f"PPO scratch run at {step:,}/{budget:,} native steps, seed {cfg['seed']}, {spec['gpu']}", flush=True
    )

    def milestone():
        path = OUT / "checkpoints" / f"step-{step:08d}.pt"
        if not path.exists():
            os.link(latest, path)  # latest is replaced atomically at subsequent saves
        if not (OUT / "evaluations" / f"step-{step:08d}.json").exists():
            validate(model, ev, ids, baseline, step, OUT)

    try:
        with (OUT / "logs/updates.jsonl").open("a+b") as log:
            if log.tell() < offset:
                raise ValueError("Scratch training log ends before its checkpoint")
            log.truncate(offset)
            if step in milestones:
                milestone()
            while step < budget:
                before = step
                next_eval = next(s for s in milestones if s > step)
                horizon = min(cfg["rollout_length"], (next_eval - step) // cfg["train_envs"])
                batch, rollout_metrics = collector.collect(model, horizon, cfg)
                diagnostics = action_statistics(model, batch, settings["action_limit_threshold"])
                lr = cfg["learning_rate"] * max(0, 1 - before / budget)
                for group in optimizer.param_groups:
                    group["lr"] = lr
                losses = update(model, optimizer, batch, cfg)
                rollouts += 1
                step += len(batch[0])
                if collector.audit["training_transitions"] != step:
                    raise RuntimeError("Native driving step count differs from the PPO batch count")
                adam_steps = int(optimizer.state[model.actor.weight]["step"].item())
                elapsed = time.monotonic() - start
                record = dict(
                    env_steps=step,
                    rollout=rollouts,
                    optimizer_steps=adam_steps,
                    elapsed_seconds=elapsed,
                    lr=lr,
                    native_episodes=collector.audit["native_episodes_checked"],
                    **rollout_metrics,
                    **losses,
                    **diagnostics,
                )
                log.write((json.dumps(record, allow_nan=False) + "\n").encode())
                log.flush()
                if step % 100_000 == 0 or step in milestones:
                    print(
                        f"{step:,}/{budget:,} | {step / elapsed:,.0f} SPS | {adam_steps:,} Adam updates | lr {lr:.8g}",
                        flush=True,
                    )
                if step in milestones or step // cfg["resume_interval"] != before // cfg["resume_interval"]:
                    atomic_save(
                        dict(
                            spec=spec,
                            model=model.state_dict(),
                            optimizer=optimizer.state_dict(),
                            env_steps=step,
                            rollouts=rollouts,
                            optimizer_steps=adam_steps,
                            elapsed_seconds=elapsed,
                            log_bytes=log.tell(),
                            collector=collector.state(),
                            torch_rng=torch.get_rng_state(),
                            cuda_rng=torch.cuda.get_rng_state(device),
                        ),
                        latest,
                    )
                if step in milestones:
                    milestone()
        write_json(
            OUT / "logs/training-complete.json",
            dict(
                env_steps=step,
                rollouts=rollouts,
                optimizer_steps=int(optimizer.state[model.actor.weight]["step"].item()),
                elapsed_seconds=elapsed,
                native_transitions=collector.audit["training_transitions"],
                gpu=spec["gpu"],
            ),
        )
    finally:
        collector.env.close()


if __name__ == "__main__":
    run()
