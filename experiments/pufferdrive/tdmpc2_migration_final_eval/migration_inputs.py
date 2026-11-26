"""Inputs and artifact paths for the fixed PufferDrive comparison."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
STRUCT = BASE / "native_multiagent_ddr_v1_struct_enc_10m"
FLAT = BASE / "native_multiagent_ddr_v1"
P1 = BASE / "native_multiagent_ppo_ddr_v1_nolstm_10m"
P0 = BASE / "native_multiagent_ppo_ddr_v1_10m"
NATIVE = BASE / "native_multiagent_tdmpc2"
RUNS = dict(struct_mppi=STRUCT, struct_actor=STRUCT, flat_mppi=FLAT, flat_actor=FLAT, p1=P1, p0=P0)
LABELS = dict(struct_mppi="Struct TD-MPC2 MPPI", struct_actor="Struct TD-MPC2 Actor-only",
              flat_mppi="Flat TD-MPC2 MPPI", flat_actor="Flat TD-MPC2 Actor-only",
              p1="Continuous PPO P1", p0="Continuous PPO P0")
STEPS = (500_000, 1_000_000, 2_000_000, 5_000_000, 8_000_000, 10_000_000)
SEED = 20261119


def checkpoint(model, step):
    final = "10m/final.pt" if RUNS[model] == FLAT else "final.pt"
    return RUNS[model] / "checkpoints" / (final if step == STEPS[-1] else f"step-{step:08d}.pt")


def archived(model, step):
    policy = model.split("_")[-1] if model.startswith(("struct_", "flat_")) else "step"
    return RUNS[model] / "evaluations" / f"{policy}-{step:08d}.csv"


def observation(model, step):
    return ROOT / "observations" / f"{model}-{step:08d}.csv"


def schedule():
    for model in RUNS:
        for step in (STEPS[-1:] if model.endswith("_actor") else STEPS):
            if checkpoint(model, step).is_file() and archived(model, step).is_file():
                yield model, step
