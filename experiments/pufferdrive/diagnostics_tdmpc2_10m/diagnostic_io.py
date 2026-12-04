"""Inputs and identity checks shared by the native multi-agent probes."""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXP = ROOT.parent
DDR = EXP / "native_multiagent_ddr_v1"
PPO = EXP / "native_multiagent_ppo_ddr_v1_10m"
RAW = ROOT / "raw"
sys.path.insert(0, str(DDR))
from native_reward_env import DenseBatch, PARAMS
from offline_common import initialize, config, load, IDS, BatchedTDMPC2, atomic_json, atomic_csv
from trips import Trips
from mixed_env import rng_copy
sys.path.insert(0, str(EXP / "native_multiagent_ppo_10m"))
import protocol_native as ppo
sys.path.append(str(EXP / "diagnose_world_model_critic"))
import numpy as np
import torch

TD_WEIGHT = DDR / "checkpoints/10m/final.pt"
PPO_WEIGHT = PPO / "checkpoints/final.pt"
SEED = 20261119
GROUP = 16


def flags(v):
    if v not in ("True", "False"):
        raise ValueError(v)
    return v == "True"


def scene_table(path):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    return {int(r["map_id"]): r for r in rows}


def clean(row):
    return flags(row["success"]) and not (flags(row["collision_rate"]) or flags(row["offroad_rate"]))


def preflight():
    paired = json.loads((PPO / "paired_analysis.json").read_text())
    p, t = (scene_table(Path(paired["source_csv"][name])) for name in ("ppo_ddr", "td_mppi"))
    assert list(p) == list(t) == IDS and len(set(IDS)) == 256
    checked = ("scenario_id", "target_track_id", "target_entity_index", "start_goal_distance")
    assert all(all(p[m][key] == t[m][key] for key in checked) for m in IDS)
    outside = [m for m in IDS if float(p[m]["start_goal_distance"]) >= 2]
    assert len(outside) == paired["outside_scenarios"] == 224
    counts = {name: sum(clean(rows[m]) for m in outside) for name, rows in (("ppo_ddr", p), ("td_mppi", t))}
    for name, n in counts.items():
        assert paired["outside_outcomes"][name]["clean_arrival"]["count"] == n
    state = load(PPO_WEIGHT)
    assert state["ego_steps"] == 10_000_000
    w = state["model"]
    shapes = {k: list(w[k].shape) for k in (
        "policy.ego_encoder.0.weight", "policy.road_encoder.0.weight", "policy.partner_encoder.0.weight",
        "policy.shared_embedding.1.weight", "policy.actor.weight", "policy.log_std",
        "lstm.weight_ih_l0", "lstm.weight_hh_l0", "cell.weight_hh")}
    assert all(torch.equal(w["cell." + k], w["lstm." + k + "_l0"])
               for k in ("weight_ih", "weight_hh", "bias_ih", "bias_hh"))
    assert shapes["lstm.weight_hh_l0"] == [1024, 256] and len(PARAMS.read_text()) > 0
    params = json.loads(PARAMS.read_text())
    assert len(params) == 29 and params == json.loads((DDR / "configs/resolved.json").read_text())["original_ddr_parameters"]
    data = dict(ppo_checkpoint=str(PPO_WEIGHT), td_checkpoint=str(TD_WEIGHT), parameter_shapes=shapes,
                ppo_model="official TanhDrive, ego/road/partner encoders, object max pooling, shared embedding, tied LSTMCell for inference",
                episode_criteria=paired["outcome_definition"]["clean_arrival"], outside_min_m=2,
                checked_pair_keys=list(checked), total=256, outside=224, clean_outside=counts,
                ppo_clean_td_incident_archived=[m for m in IDS if clean(p[m]) and
                    (flags(t[m]["collision_rate"]) or flags(t[m]["offroad_rate"]))])
    atomic_json(ROOT / "verification.json", data)
    print(f"权重核验：自车 8→64、道路 13→64、交通车 7→64，拼接 192→256，LSTM(256)（推理共权 LSTMCell）；相同 224 个目标外场景及目标车，到达且全程无碰撞、无出界：PPO {counts['ppo_ddr']}/224，TD-MPC2 MPPI {counts['td_mppi']}/224。", flush=True)
    return data


def make_agent():
    initialize()
    torch._inductor.config.triton.cudagraphs = False
    cfg = config(ROOT)
    cfg.compile = False
    cfg.drive_reward_mode = "ddr-v1"
    assert cfg.drive_envs == GROUP and cfg.drive_eval_seed == SEED
    agent = BatchedTDMPC2(cfg, GROUP)
    state = load(TD_WEIGHT)
    assert state["step"] == state["updates"] == 10_000_000 and state["gamma"] == agent.discount == .95
    agent.load(state)
    agent.model.eval()
    return agent


def make_env(agent, ids, background):
    cfg = agent.cfg
    return DenseBatch(cfg.drive_validation_dir, len(ids), SEED, cfg.drive_workers,
                      map_ids=ids, network=background, evaluation=True)


def array(x):
    return x.detach().cpu().numpy()


def read_group(offset):
    with np.load(RAW / f"replay-{offset:03d}.npz") as f:
        return dict(f)
