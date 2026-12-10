"""Shared paths, atomic state machine, cache enforcement, and GPU/read-only guards for Stage 9 Prep."""
from copy import deepcopy
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo

TZ = ZoneInfo("Asia/Shanghai")
CACHE_DIR = Path("/tmp/from_scratch_p1_spowl_cache")

PREP_ROOT = Path(__file__).resolve().parent
FROM_SCRATCH_ROOT = PREP_ROOT.parent
STAGE8_ROOT = FROM_SCRATCH_ROOT / "stage8_from_scratch"
V2_SHARED = STAGE8_ROOT / "v2_unsat_shared"
READONLY_150K = STAGE8_ROOT / "reports" / "readonly_150k_and_ablations"
TDMPC2_REPO = FROM_SCRATCH_ROOT.parents[2]

PHASE_A_DIR = PREP_ROOT / "phase_a"
PHASE_B_DIR = PREP_ROOT / "phase_b"
STATE_PATH = PREP_ROOT / "stage9_prep_state.json"

EVAL_SEED = 20261119
BOOTSTRAP_DRAWS = 20000

PROTECTED_DIRS = (
    TDMPC2_REPO / "tdmpc2",
    STAGE8_ROOT / "B_v2_unsat",
    STAGE8_ROOT / "C_v2_unsat",
    STAGE8_ROOT / "C_p1_bptt",
    STAGE8_ROOT / "v2_unsat_shared",
    READONLY_150K,
)

DEFAULT_STATE = {
    "formal_training_updates": 0,
    "phase_a": {
        "status": "PENDING",
        "fp32_single_step": False,
        "fp32_100_step": False,
        "fp32_1000_step": False,
        "fp32_closed_loop": False,
        "can_reuse_legacy_fp32_evals": False,
        "tf32_benchmark": False,
    },
    "phase_b": {
        "status": "BLOCKED",
        "gate_ablation": False,
        "cost_cross_ablation": False,
    },
    "stage9_training": {
        "authorized": False,
        "started": False,
    },
}


def now_iso() -> str:
    return datetime.now(TZ).isoformat(timespec="seconds")


def ensure_cache_env() -> dict[str, str]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    env_updates = {}
    for key in ("TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "TMPDIR"):
        os.environ[key] = str(CACHE_DIR)
        env_updates[key] = str(CACHE_DIR)
    return env_updates


def add_stage8_sys_path():
    for p in (str(READONLY_150K), str(V2_SHARED), str(STAGE8_ROOT)):
        if p not in sys.path:
            sys.path.insert(0, p)
    import common_v2  # noqa: F401 - registers upstream pufferdrive & tdmpc2 paths via assets/setup4


def atomic_write_bytes(path: Path, data: bytes):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_write_json(path: Path, obj):
    text = json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False,
                      default=lambda v: v.item() if hasattr(v, "item") else str(v)) + "\n"
    atomic_write_bytes(path, text.encode("utf-8"))


def atomic_write_text(path: Path, text: str):
    atomic_write_bytes(path, text.encode("utf-8"))


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_or_init_state() -> dict:
    if STATE_PATH.exists():
        state = read_json(STATE_PATH)
    else:
        state = deepcopy(DEFAULT_STATE)
        atomic_write_json(STATE_PATH, state)
    assert state["formal_training_updates"] == 0
    assert state["stage9_training"]["authorized"] is False
    assert state["stage9_training"]["started"] is False
    return state


def save_state(state: dict):
    assert state["formal_training_updates"] == 0, "Formal training updates must stay 0!"
    assert state["stage9_training"]["authorized"] is False, "Stage 9 training is never authorized!"
    assert state["stage9_training"]["started"] is False, "Stage 9 training must never start!"
    atomic_write_json(STATE_PATH, state)


def update_state(mutate_fn):
    state = load_or_init_state()
    mutate_fn(state)
    save_state(state)
    return state


def gpu_snapshot() -> dict:
    snap = {"timestamp": now_iso(), "gpu": None, "processes": [], "raw_error": None}
    try:
        q = subprocess.run(
            ["nvidia-smi",
             "--query-gpu=index,name,uuid,pci.bus_id,memory.total,memory.used,memory.free,utilization.gpu,power.draw,power.limit,temperature.gpu",
             "--format=csv,noheader,nounits"],
            check=True, text=True, capture_output=True, timeout=15,
        )
        lines = [line.strip() for line in q.stdout.strip().splitlines() if line.strip()]
        if lines:
            parts = [p.strip() for p in lines[0].split(",")]
            snap["gpu"] = {
                "index": int(parts[0]),
                "name": parts[1],
                "uuid": parts[2],
                "pci_bus_id": parts[3],
                "memory_total_mib": float(parts[4]),
                "memory_used_mib": float(parts[5]),
                "memory_free_mib": float(parts[6]),
                "utilization_gpu_pct": float(parts[7]),
                "power_draw_w": float(parts[8]),
                "power_limit_w": float(parts[9]),
                "temperature_c": float(parts[10]),
            }
        p = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_gpu_memory",
             "--format=csv,noheader,nounits"],
            check=True, text=True, capture_output=True, timeout=15,
        )
        for line in p.stdout.strip().splitlines():
            if not line.strip():
                continue
            parts = [x.strip() for x in line.split(",")]
            if len(parts) >= 3:
                snap["processes"].append({
                    "pid": int(parts[0]),
                    "process_name": parts[1],
                    "used_gpu_memory_mib": float(parts[2]),
                })
        snap["has_external_contention"] = any(
            proc["pid"] != os.getpid() for proc in snap["processes"]
        )
    except Exception as exc:
        snap["raw_error"] = repr(exc)
    return snap


def protected_tree_signature() -> dict:
    """Record file count, total bytes, and max mtime_ns for all strictly read-only directories."""
    sig = {}
    for directory in PROTECTED_DIRS:
        count = 0
        total_bytes = 0
        max_mtime_ns = 0
        for root, _, files in os.walk(directory):
            for name in files:
                if name.endswith(".pyc") or "__pycache__" in root:
                    continue
                fp = Path(root) / name
                try:
                    st = fp.stat()
                except FileNotFoundError:
                    continue
                count += 1
                total_bytes += st.st_size
                if st.st_mtime_ns > max_mtime_ns:
                    max_mtime_ns = st.st_mtime_ns
        sig[str(directory)] = {
            "files": count,
            "total_bytes": total_bytes,
            "max_mtime_ns": max_mtime_ns,
        }
    return sig


def verify_protected_unchanged(before_sig: dict) -> dict:
    after_sig = protected_tree_signature()
    diffs = {}
    for k, before in before_sig.items():
        after = after_sig.get(k)
        if after != before:
            diffs[k] = {"before": before, "after": after}
    return {"unchanged": len(diffs) == 0, "diffs": diffs, "checked_dirs": list(before_sig.keys())}
