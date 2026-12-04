"""Isolated paths and reproducible study configuration."""
import csv
import json
from pathlib import Path
import sys

OUT=Path(__file__).resolve().parent
PHYS=next(p for p in OUT.parents if (p/"phys_world_model.py").is_file())
EXP=PHYS.parent
ROOT=EXP.parents[1]
STAGE0=PHYS/"stage0_audit"
SPOWL=EXP/"native_multiagent_spowl_ddr_v1_struct_enc_10m"
CHECKPOINT=SPOWL/"checkpoints/resume.pt"
DRIVE=ROOT.parent/"pufferdrive/PufferDrive/pufferlib/ocean/drive/drive.h"
RESULTS=OUT/"results"
DATA=OUT/"data"
MODES={"P0":None,"P1_nohist":1.,"P1_h1_drop0":0.,"P1_h1_drop10":.1,"P1_h1_drop15":.15}
SEED=20261202

def read(path):
    return json.loads(path.read_text())

def save(path,payload):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload,indent=2,ensure_ascii=False,allow_nan=False,default=lambda x:x.item())+"\n")
    tmp.replace(path)

def write_rows(path,rows):
    assert rows
    with path.open("w",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def read_rows(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))

def stage0_imports():
    import numpy
    try:
        import scipy.optimize
    except ModuleNotFoundError:
        # SciPy's original CPU matcher is installed for system CPython 3.10.
        sys.path.append("/home/liangshuang/.local/lib/python3.10/site-packages")
        import scipy.optimize
    sys.path.insert(0,str(STAGE0))
    import partner_matching, probe_data
    return partner_matching,probe_data

def open_snapshot():
    import torch
    sys.path.insert(0,str(PHYS))
    saved=torch.load(CHECKPOINT,map_location="cpu",mmap=True,weights_only=False)
    assert saved["step"]==saved["updates"]==10_000_000
    assert saved["buffer"]["_storage"]["_len"]==1_000_000
    return saved

def phys_params():
    sys.path.insert(0,str(PHYS))
    import experiment_io
    return experiment_io,read(PHYS/"configs/calibrated_phys_params.json")
