"""Re-evaluate a saved PPO checkpoint using the historical native validation loop."""

import argparse
from pathlib import Path

import torch

from policy import GaussianPolicy
from protocol import HERE, read, reference, validate


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    cfg = read(HERE / "config.json")
    native, ev, ids, baseline = reference(cfg)
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if saved["spec"]["config"] != cfg or saved["spec"]["adapter"] != native["drive_adapter_version"]:
        raise ValueError("Checkpoint is incompatible with this SDC-PPO experiment")
    torch.set_float32_matmul_precision("high")
    model = GaussianPolicy(cfg["hidden_size"], cfg["initial_log_std"]).cuda()
    model.load_state_dict(saved["model"])
    validate(model, ev, ids, baseline, saved["env_steps"], HERE / "recheck" / saved["spec"]["mode"])
