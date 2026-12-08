"""Paths, immutable data and legacy interfaces for the v2 experiment."""
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

SHARED=Path(__file__).resolve().parent
ROOT=SHARED.parent
sys.path.insert(0,str(ROOT))
from runtime import (PROTOCOL, MASTER, Replay, make, configure_device as configure_runtime, save, write_json,
                     assets, make_env, Planner, LifecycleCollector, Rollout)
from io05 import atomic
from evaluate_stage8 import frozen_cohort

REPORTS=ROOT/"reports"
OLD=ROOT/"C_p1_bptt"
OLD_500=OLD/"checkpoints/step-00500000.pt"
OLD_REPLAY=SHARED/"old_C_archive/resume-before-stop.pt"
STOPPED=SHARED/"old_C_archive/resume-stopped.pt"
INITIAL=SHARED/"initial_replay_1000.pt"
FROZEN_MASTER=SHARED/"master_init_v2_seed1.pt"
CONFIG=SHARED/"v2_unsat_config.json"
PREFLIGHT=SHARED/"preflight_v2.json"
DIRS={"C":"C_v2_unsat","B":"B_v2_unsat"}
SEED=1
EVAL_SEED=20261119
AT=(50_000,100_000,150_000,200_000)
_native_build_dir=None


def configure_device():
    global _native_build_dir
    if _native_build_dir is not None:
        return
    # The legacy native cache helper overwrites its .so files in place.
    # Give it an exclusive directory for this process so another invocation
    # cannot invalidate an ELF relocation in a library ctypes already mapped.
    private=TemporaryDirectory(dir=os.environ["TMPDIR"],prefix="v2-native-")
    try:
        with patch.dict(os.environ,{"TMPDIR":private.name}):
            configure_runtime()
    except BaseException:
        private.cleanup()
        raise
    _native_build_dir=private


def native_ddr_library():
    assert _native_build_dir is not None
    library=Path(_native_build_dir.name)/"ddr_readonly/build/ddr_bridge.so"
    return {"path":str(library),"inode":library.stat().st_ino}


def text(path,message):
    atomic(path,lambda file:file.write(message.encode()))


def old_learner(path=OLD_500):
    import torch
    agent,_=make("C",fused=False)
    if path!=MASTER:
        ckpt=torch.load(path,mmap=True,map_location="cpu",weights_only=True)
        agent.model.load_state_dict(ckpt["model"],strict=True)
    return agent
