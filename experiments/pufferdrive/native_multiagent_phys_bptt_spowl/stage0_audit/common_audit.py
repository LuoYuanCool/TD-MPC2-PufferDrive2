"""Paths and output helpers for the independent, read-only Stage 0 study."""
from pathlib import Path
import json

OUT=Path(__file__).resolve().parent
PHYS=OUT.parent
PROJECT=PHYS.parents[2]
EXP=PHYS.parent
SPOWL=EXP/"native_multiagent_spowl_ddr_v1_struct_enc_10m"
CK=SPOWL/"checkpoints/resume.pt"
DATA=OUT/"data"
RESULTS=OUT/"results"
PUFFER=PROJECT.parent/"pufferdrive/PufferDrive"
DRIVE=PUFFER/"pufferlib/ocean/drive/drive.h"
SEED=20261201


def read(path):
    return json.loads(path.read_text())


def dump(path,data):
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False,default=lambda x:x.item())+"\n")
    temp.replace(path)


def torch_inputs():
    import sys
    import torch
    sys.path.insert(0,str(PHYS))
    import experiment_io
    if not CK.exists():
        raise FileNotFoundError(f"Required full 10M checkpoint missing: {CK}")
    state=torch.load(CK,mmap=True,map_location="cpu",weights_only=False)
    assert state["step"]==state["updates"]==10_000_000
    assert state["buffer"]["_storage"]["_len"]==1_000_000
    return state,experiment_io
