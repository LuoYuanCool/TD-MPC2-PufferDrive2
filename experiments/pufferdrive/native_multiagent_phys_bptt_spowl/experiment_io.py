"""Resolve existing local assets without writing to their directories."""
from pathlib import Path
import csv
import json
import sys

import numpy as np
import torch

OUT=Path(__file__).resolve().parent
SPOWL=OUT.parent/"native_multiagent_spowl_ddr_v1_struct_enc_10m"
DIAG=SPOWL/"gradient_diagnostics"
sys.path.insert(0,str(DIAG))
sys.path.insert(0,str(SPOWL))
from collect import model, DenseBatch, CHECKPOINT
from offline_common import load, read
from native_reward_env import PARAMS
from mixed_env import NATIVE_CONFIG

HORIZONS=(1,3,5)
CALIBRATION_SEED=20261130
EVAL_SEED=20261119


def dump(path,data):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
    tmp.replace(path)


def write_csv(path,data):
    tmp=path.with_suffix(".tmp")
    with tmp.open("w", newline="") as file:
        writer=csv.DictWriter(file,fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    tmp.replace(path)


def read_anchors():
    with (DIAG/"anchors.csv").open(newline="") as f:
        anchors=list(csv.DictReader(f))
    for row in anchors:
        for k in ("state_id","offset","lane","tick","map_id","target_track_id","q_head_0","q_head_1"):
            row[k]=int(row[k])
    assert len(anchors)==len({r["scenario_id"] for r in anchors})==80
    return anchors


def physical(params, device):
    from phys_world_model import PhysWorldModel, SmoothParams
    cfg=NATIVE_CONFIG["env"]
    assert cfg["dt"]==.1
    return PhysWorldModel(read(PARAMS),SmoothParams(**params),radius=cfg["goal_radius"],goal_speed=cfg["goal_speed"]).to(device)
