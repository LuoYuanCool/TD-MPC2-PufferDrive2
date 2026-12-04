"""Extend the native-reward PPO checkpoint using the original rollout, update and evaluator."""

import json
import os
from pathlib import Path
import sys
import time

import torch

OUT = Path(__file__).resolve().parent
SETTINGS = json.loads((OUT / "config.json").read_text())
SOURCE = (OUT / SETTINGS["source_run"]).resolve()
sys.path.insert(0, str(SOURCE))

from policy import GaussianPolicy, update
from protocol import read, reference, validate, write_json
from rollout import Collector
from trainer.pufferdrive import atomic_save
from results import finish, learning_curve


def load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def run():
    if SETTINGS["lr_schedule"] != "linear_over_total_steps":
        raise ValueError("Unsupported learning-rate schedule")
    for subdir in ("logs", "checkpoints", "evaluations"):
        (OUT / subdir).mkdir(exist_ok=True)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")

    source_file = SOURCE / SETTINGS["source_checkpoint"]
    state = load(source_file)
    source_spec = state["spec"]
    original = source_spec["config"]
    first_step = SETTINGS["source_steps"]
    if (
        source_spec != read(SOURCE / "run_config.json")
        or source_spec["mode"] != "formal"
        or state["env_steps"] != original["steps"]
        or state["env_steps"] != first_step
        or state["collector"]["audit"]["training_transitions"] != first_step
    ):
        raise ValueError("Expected the completed original 10M formal checkpoint, including collector state")
    native, ev, ids, baseline = reference(original)
    if ids != source_spec["validation_map_ids"] or ev.drive_eval_seed != 20261119:
        raise ValueError("Fixed native validation protocol differs from the 10M run")
    budget = SETTINGS["steps"]
    milestones = SETTINGS["milestones"]
    cfg = dict(original, steps=budget, milestones=milestones)
    if (
        not milestones
        or milestones != sorted(set(milestones))
        or milestones[0] <= first_step
        or milestones[-1] != budget
        or any(s % cfg["train_envs"] for s in milestones)
    ):
        raise ValueError("Invalid continuation milestones for this SDC batch size")
    source_seconds = state["elapsed_seconds"]
    spec = dict(
        source_spec,
        mode="continuation",
        budget=budget,
        config=cfg,
        gpu=torch.cuda.get_device_name(device),
        source_checkpoint=str(source_file),
        source_steps=first_step,
        source_milestones=original["milestones"],
        source_seconds=source_seconds,
        source_rollouts=state["rollouts"],
        source_last_lr=state["optimizer"]["param_groups"][0]["lr"],
        lr_schedule=SETTINGS["lr_schedule"],
        lr_formula=SETTINGS["lr_formula"],
        first_continuation_lr=cfg["learning_rate"] * (1 - first_step / budget),
    )
    config_path = OUT / "run_config.json"
    if config_path.exists() and read(config_path) != spec:
        raise ValueError("Existing continuation has a different configuration")
    write_json(config_path, spec)
    latest = OUT / "checkpoints/latest.pt"
    log_offset = 0
    if latest.exists():
        state = load(latest)
        if state["spec"] != spec:
            raise ValueError("Local resume checkpoint does not belong to this continuation")
        log_offset = state["log_bytes"]
    step, rollouts, elapsed = state["env_steps"], state["rollouts"], state["elapsed_seconds"]
    if not first_step <= step <= budget:
        raise ValueError("Checkpoint step outside the continuation budget")
    model = GaussianPolicy(cfg["hidden_size"], cfg["initial_log_std"]).to(device)
    model.load_state_dict(state["model"])
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"], eps=cfg["adam_eps"])
    optimizer.load_state_dict(state["optimizer"])
    collector = Collector(cfg, native, state["collector"])
    torch.set_rng_state(state["torch_rng"])
    torch.cuda.set_rng_state(state["cuda_rng"], device)
    del state
    start = time.monotonic() - elapsed
    print(
        f"Restored policy, Adam, RNGs and {cfg['train_envs']} native scenarios at {step:,} steps; "
        f"next update LR {cfg['learning_rate'] * (1 - step / budget):.8g}.",
        flush=True,
    )

    def record_milestone():
        checkpoint = OUT / "checkpoints" / f"step-{step:08d}.pt"
        if not checkpoint.exists():
            # latest.pt is replaced atomically; the milestone retains this full state.
            os.link(latest, checkpoint)
        measured = OUT / "evaluations" / f"step-{step:08d}.json"
        if not measured.is_file():
            validate(model, ev, ids, baseline, step, OUT)
        learning_curve(SOURCE, OUT, spec, ids, baseline, step)

    try:
        with (OUT / "logs/updates.jsonl").open("a+b") as log:
            if log.tell() < log_offset:
                raise ValueError("Continuation log ends before the local resume checkpoint")
            log.truncate(log_offset)
            if step in milestones:
                record_milestone()
            else:
                learning_curve(SOURCE, OUT, spec, ids, baseline, step)
            while step < budget:
                before = step
                next_check = next(s for s in milestones if s > before)
                horizon = min(cfg["rollout_length"], (next_check - before) // cfg["train_envs"])
                batch, rollout_stats = collector.collect(model, horizon, cfg)
                lr = cfg["learning_rate"] * (1 - before / budget)
                for param_group in optimizer.param_groups:
                    param_group["lr"] = lr
                losses = update(model, optimizer, batch, cfg)
                step += len(batch[0])
                rollouts += 1
                elapsed = time.monotonic() - start
                if collector.audit["training_transitions"] != step:
                    raise RuntimeError("SDC transition count differs from the cumulative step count")
                record = dict(
                    env_steps=step,
                    rollout=rollouts,
                    elapsed_seconds=elapsed,
                    lr=lr,
                    native_episodes=collector.audit["native_episodes_checked"],
                    **rollout_stats,
                    **losses,
                )
                log.write((json.dumps(record, allow_nan=False) + "\n").encode())
                log.flush()
                if step % 100_000 == 0 or step in milestones:
                    print(
                        f"{step:,}/{budget:,} SDC steps | {(step - first_step) / (elapsed - source_seconds):,.0f} "
                        f"continuation SPS | lr {lr:.8g}",
                        flush=True,
                    )
                if step in milestones or before // cfg["resume_interval"] != step // cfg["resume_interval"]:
                    atomic_save(
                        dict(
                            model=model.state_dict(),
                            optimizer=optimizer.state_dict(),
                            spec=spec,
                            env_steps=step,
                            rollouts=rollouts,
                            elapsed_seconds=elapsed,
                            log_bytes=log.tell(),
                            torch_rng=torch.get_rng_state(),
                            cuda_rng=torch.cuda.get_rng_state(device),
                            collector=collector.state(),
                        ),
                        latest,
                    )
                if step in milestones:
                    record_milestone()
        finish(SOURCE, OUT, spec, ids, baseline, elapsed - source_seconds)
        print("50M training, all four deterministic validations and the final CSV are complete.", flush=True)
    finally:
        collector.env.close()


if __name__ == "__main__":
    run()
