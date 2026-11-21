"""Local paths, saved experiment configuration, and native validation data."""

import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("TDMPC2_ROOT", HERE.parents[2])).resolve()
RAW = HERE / "raw"
FIXED = ROOT / "experiments/pufferdrive/migration_fixed"
sys.path.insert(0, str(ROOT / "tdmpc2"))
sys.path.insert(0, str(FIXED.parent / "migration_audit"))
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(ROOT / ".inductor-cache"))
os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "6")
os.environ.setdefault("TORCHDYNAMO_INLINE_INBUILT_NN_MODULES", "1")
os.environ.setdefault("LAZY_LEGACY_OP", "0")
import numpy as np
import torch
from omegaconf import OmegaConf
from common.parser import cfg_to_dataclass
from trainer.pufferdrive import BatchedTDMPC2
from envs.pufferdrive import ScenarioBatch as ScenarioBatch, native

torch.set_num_threads(2)
torch.set_float32_matmul_precision("high")
torch.backends.cudnn.benchmark = True
MODELS = ("online", "expert")
LABEL = "tdmpc2-seed-1"


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps(value, indent=2, allow_nan=False, ensure_ascii=False, default=lambda v: v.item()) + "\n"
    )
    tmp.replace(path)


def run_dir(model):
    return FIXED / ("h3-10000000-steps" + ("-expert-init" if model == "expert" else ""))


def weights(model):
    return run_dir(model) / "checkpoints" / LABEL / ("final.pt" if model == "online" else "step-07624832.pt")


def config(model, compiled=True):
    values = read(run_dir(model) / "configs" / (LABEL + ".json"))
    values["compile"] = compiled
    cfg = cfg_to_dataclass(OmegaConf.create(values))
    assert cfg.drive_adapter_version == native.ADAPTER_VERSION
    return cfg


def get_agent(model, compiled=True):
    cfg = config(model, compiled)
    torch.manual_seed(cfg.seed)
    agent = BatchedTDMPC2(cfg, cfg.drive_envs)
    agent.load(str(weights(model)))
    agent.model.eval()
    return agent


def ids(model):
    values = read(run_dir(model) / "configs/validation-map-ids.json")
    assert len(set(values)) == len(values) == 256
    return values


def trajectories(model):
    """One dict per map, including terminal observation and actual native event codes."""
    base = RAW / model
    meta = read(base / "episodes.json")
    output = {}
    for fn in sorted(base.glob("trajectories-*.npz")):
        with np.load(fn) as f:
            arrays = dict(f)
        for lane, mid in enumerate(arrays.pop("ids")):
            mid = int(mid)
            row = meta[str(mid)]
            length = row["length"]
            output[mid] = {key: val[lane, : length + int(key == "obs")] for key, val in arrays.items()}
            output[mid]["row"] = row
    assert set(output) == set(ids(model))
    return output
