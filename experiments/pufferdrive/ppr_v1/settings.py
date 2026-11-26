from pathlib import Path
import json
import os
import sys

ROOT = Path(__file__).resolve().parent
NATIVE = ROOT.parent / "native_multiagent_tdmpc2"
sys.path.insert(0, str(NATIVE))
from paths import PUFFER
os.chdir(PUFFER)
from mixed_env import MixedBatch, CAP, PPO_CHECKPOINT, PPO_RECORD
from validation import atomic_json, atomic_csv
from trips import Trips
from training import Collector
import numpy as np
import torch

REFERENCE = json.loads((NATIVE / "configs/resolved.json").read_text())
BASE = REFERENCE["tdmpc2"]
IDS = json.loads((NATIVE / "configs/validation-map-ids.json").read_text())
STAGES = (100_000, 250_000, 500_000, 1_000_000, 2_000_000)
OFFLINE = ROOT / "offline"
TEACHER_SEED = 20261124

@torch.no_grad()
def teacher_actions(env, enabled, generator=None):
    lanes = np.flatnonzero(enabled)
    slots = lanes * CAP + env.targets[lanes]
    ix = torch.as_tensor(slots, device=env.h.device)
    state = {"lstm_h": env.h.index_select(0, ix), "lstm_c": env.c.index_select(0, ix)}
    dist, _ = env.network.forward_eval(torch.as_tensor(env.obs[lanes], device=ix.device), state)
    control = dist.mean
    if generator is not None:
        noise = torch.randn(control.shape, device=ix.device, generator=generator)
        control = control + dist.log_std.exp() * noise
    env.h.index_copy_(0, ix, state["lstm_h"])
    env.c.index_copy_(0, ix, state["lstm_c"])
    out = np.zeros((env.size, 2), np.float32)
    out[lanes] = control.tanh().cpu().numpy()
    return out
