"""Shared utilities, strict FP32 precision lock, read-only guard, and 10M warm-start loader."""
import dataclasses
from datetime import datetime
import json
import os
from pathlib import Path
import random
import subprocess
import sys

import numpy as np
import torch

ROOT = Path("/home/liangshuang/tdmpc2/experiments/pufferdrive/shared_param_spowl_selfplay")
BRIDGE_DIR = ROOT / "bridge"
C_DIR = ROOT / "C_shared_selfplay"
B_DIR = ROOT / "B_single_actor_cont"
EVAL_DIR = ROOT / "evaluations"
REPORT_DIR = ROOT / "reports"
CACHE_DIR = Path("/tmp/shared_param_spowl_cache")

PROJECT_ROOT = Path("/home/liangshuang/tdmpc2")
SPOWL_10M_DIR = PROJECT_ROOT / "experiments/pufferdrive/native_multiagent_spowl_ddr_v1_struct_enc_10m"
STRUCT_10M_DIR = PROJECT_ROOT / "experiments/pufferdrive/native_multiagent_ddr_v1_struct_enc_10m"
DDR_V1_DIR = PROJECT_ROOT / "experiments/pufferdrive/native_multiagent_ddr_v1"
NATIVE_DIR = PROJECT_ROOT / "experiments/pufferdrive/native_multiagent_tdmpc2"
OFFLINE_A_DIR = PROJECT_ROOT / "experiments/pufferdrive/vanilla_offline_a"
PPR_DIR = PROJECT_ROOT / "experiments/pufferdrive/ppr_v1"

RESUME_10M = SPOWL_10M_DIR / "checkpoints/resume.pt"
VAL_MAP_IDS_PATH = SPOWL_10M_DIR / "configs/validation-map-ids.json"

PROTECTED_DIRS = (
    PROJECT_ROOT / "tdmpc2",
    SPOWL_10M_DIR,
    STRUCT_10M_DIR,
    DDR_V1_DIR,
    NATIVE_DIR,
    PROJECT_ROOT / "experiments/pufferdrive/from_scratch_p1_spowl",
)

TRAIN_SEED = 1
EVAL_SEED = 20261119
BOOTSTRAP_DRAWS = 20_000
LR_WARMSTART = 1e-4
ENC_LR_SCALE = 0.3
WARMUP_WORLD_STEPS = 10_000
TRAIN_WORLD_STEPS = 200_000
MILESTONE_WORLD_STEPS = (50_000, 100_000, 150_000, 200_000)


def ensure_cache_env() -> dict[str, str]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    env_map = {
        "TORCHINDUCTOR_CACHE_DIR": str(CACHE_DIR),
        "TRITON_CACHE_DIR": str(CACHE_DIR),
        "TMPDIR": str(CACHE_DIR),
    }
    os.environ.update(env_map)
    return env_map


def ensure_output_dirs():
    for d in (ROOT, BRIDGE_DIR, C_DIR, B_DIR, EVAL_DIR, REPORT_DIR, CACHE_DIR):
        d.mkdir(parents=True, exist_ok=True)


def add_readonly_sys_paths():
    for p in (SPOWL_10M_DIR, STRUCT_10M_DIR, DDR_V1_DIR, OFFLINE_A_DIR, PPR_DIR, NATIVE_DIR, PROJECT_ROOT / "tdmpc2"):
        s = str(p)
        if s not in sys.path:
            sys.path.append(s)


def enforce_strict_fp32(seed: int | None = None, *, label: str = "") -> dict:
    """Strictly disable TF32 everywhere (Section VI.9) and log precision flags."""
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = True
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    info = {
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "cuda_matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "seed": seed,
    }
    assert info["float32_matmul_precision"] == "highest", info
    assert info["cuda_matmul_allow_tf32"] is False, info
    assert info["cudnn_allow_tf32"] is False, info
    prefix = f"[{label}] " if label else ""
    print(
        f"{prefix}Precision locked: matmul_precision={info['float32_matmul_precision']}, "
        f"cuda.matmul.allow_tf32={info['cuda_matmul_allow_tf32']}, "
        f"cudnn.allow_tf32={info['cudnn_allow_tf32']}, seed={seed}",
        flush=True,
    )
    return info


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def read_json(path: Path):
    return json.loads(Path(path).read_text())


def atomic_write_text(path: Path, text: str):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text)
    tmp.replace(path)


def atomic_write_json(path: Path, obj):
    atomic_write_text(path, json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def atomic_torch_save(obj, path: Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def gpu_snapshot() -> dict:
    try:
        g = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip()
        parts = [x.strip() for x in g.split(",")]
        return {
            "timestamp": now_iso(),
            "index": int(parts[0]),
            "name": parts[1],
            "memory_total_mib": float(parts[2]),
            "memory_used_mib": float(parts[3]),
            "memory_free_mib": float(parts[4]),
            "utilization_gpu_pct": float(parts[5]),
            "power_draw_w": float(parts[6]),
        }
    except Exception as exc:
        return {"timestamp": now_iso(), "error": str(exc)}


def protected_tree_signature() -> dict:
    """Snapshot file count, total bytes, and max mtime across read-only dirs (ignoring __pycache__)."""
    sig = {}
    for d in PROTECTED_DIRS:
        if not d.exists():
            sig[str(d)] = {"exists": False}
            continue
        count = 0
        total_bytes = 0
        max_mtime_ns = 0
        for root_dir, dirnames, filenames in os.walk(d):
            dirnames[:] = [x for x in dirnames if x != "__pycache__"]
            for fn in filenames:
                if fn.endswith(".pyc"):
                    continue
                p = os.path.join(root_dir, fn)
                try:
                    st = os.lstat(p)
                except OSError:
                    continue
                count += 1
                total_bytes += st.st_size
                if st.st_mtime_ns > max_mtime_ns:
                    max_mtime_ns = st.st_mtime_ns
        sig[str(d)] = {
            "exists": True,
            "files": count,
            "total_bytes": total_bytes,
            "max_mtime_ns": max_mtime_ns,
        }
    return sig


def verify_protected_unchanged(baseline: dict) -> dict:
    cur = protected_tree_signature()
    diffs = {}
    for k, old_v in baseline.items():
        if cur.get(k) != old_v:
            diffs[k] = {"before": old_v, "after": cur.get(k)}
    return {
        "unchanged": len(diffs) == 0,
        "checked_dirs": list(baseline.keys()),
        "diffs": diffs,
    }


def load_spowl_cfg_and_safety(*, lr: float = LR_WARMSTART, compile_flag: bool = True, seed: int = TRAIN_SEED):
    """Load exact original Full SPOWL configuration with updated lr (keeping steps=10M so CostReplay capacity=1M!)."""
    add_readonly_sys_paths()
    from spowl_agent import configuration as spowl_configuration

    orig_cfg, safety = spowl_configuration()
    # Keep cfg.steps = 10_000_000 and cfg.buffer_size = 1_000_000 so CostReplay.capacity == 1_000_000!
    cfg = dataclasses.replace(
        orig_cfg,
        lr=float(lr),
        enc_lr_scale=float(ENC_LR_SCALE),
        seed=int(seed),
        compile=bool(compile_flag),
        work_dir=str(ROOT),
        drive_output=str(ROOT),
    )
    assert cfg.buffer_size == 1_000_000 and cfg.steps == 10_000_000
    assert cfg.horizon == 3 and cfg.batch_size == 256 and cfg.drive_envs == 16
    assert abs(cfg.lr - lr) < 1e-12 and abs(cfg.enc_lr_scale - 0.3) < 1e-12
    assert abs(safety["cost_discount"] - 0.997) < 1e-12
    assert abs(safety["cost_limit"] - 0.2987392118022703) < 1e-12
    return cfg, safety


def create_warmstart_spowl_agent(
    driver_or_layout,
    *,
    checkpoint_path: Path = RESUME_10M,
    lr: float = LR_WARMSTART,
    compile_flag: bool = True,
    seed: int = TRAIN_SEED,
    reset_actor_update_count: bool = True,
):
    """Instantiate fresh StructuredSPOWL (fresh optim + pi_optim with lr=1e-4) and load ONLY model + scale."""
    add_readonly_sys_paths()
    from spowl_agent import StructuredSPOWL

    cfg, safety = load_spowl_cfg_and_safety(lr=lr, compile_flag=compile_flag, seed=seed)
    agent = StructuredSPOWL(cfg, driver_or_layout, safety)

    # Verify fresh optimizers have empty state and exact original parameter groups with lr=1e-4 / enc_lr=3e-5
    assert len(agent.optim.state) == 0 and len(agent.pi_optim.state) == 0
    assert abs(agent.optim.param_groups[0]["lr"] - lr * ENC_LR_SCALE) < 1e-12
    for g in agent.optim.param_groups[1:]:
        assert abs(g["lr"] - lr) < 1e-12
    assert abs(agent.pi_optim.param_groups[0]["lr"] - lr) < 1e-12

    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False, mmap=True)
    assert "model" in saved, f"Missing 'model' in {checkpoint_path}"
    agent.load(saved)
    if "scale" in saved:
        agent.scale.load_state_dict(saved["scale"])
    if reset_actor_update_count:
        with torch.no_grad():
            agent.model.actor_update_count.zero_()

    # Verify cost_limit buffer matches 10M original value
    assert abs(float(agent.model.cost_limit.item()) - 0.2987392118022703) < 1e-6
    meta = {
        "source_checkpoint": str(checkpoint_path),
        "source_step": saved.get("step"),
        "source_updates": saved.get("updates"),
        "loaded_scale_value": float(agent.scale.value.item()),
        "lagrange_multiplier": float(agent.model.lagrange_multiplier.item()),
        "penalty_multiplier": float(agent.model.penalty_multiplier.item()),
        "cost_limit": float(agent.model.cost_limit.item()),
        "actor_update_count": int(agent.model.actor_update_count.item()),
        "lr": float(lr),
        "enc_lr": float(agent.optim.param_groups[0]["lr"]),
    }
    del saved
    return agent, cfg, safety, meta
