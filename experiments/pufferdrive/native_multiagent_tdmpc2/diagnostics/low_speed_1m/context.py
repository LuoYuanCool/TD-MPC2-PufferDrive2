from pathlib import Path
import json, os, sys
import numpy as np

OUT=Path(__file__).resolve().parent
RUN=OUT.parents[1]
sys.path.insert(0,str(RUN))
from paths import PUFFER, PROJECT
os.chdir(PUFFER)
from mixed_env import MixedBatch, CAP, ARRAYS, PTR, TripStep, native_copy
from validation import atomic_json, atomic_csv
from trips import Trips
import torch
from omegaconf import OmegaConf
from common.parser import cfg_to_dataclass
from trainer.pufferdrive import BatchedTDMPC2
from common import math as tm

CFG=json.loads((RUN/'configs/resolved.json').read_text())['tdmpc2']
IDS=json.loads((RUN/'configs/validation-map-ids.json').read_text())
SEED=CFG['drive_eval_seed']
RAW=OUT/'raw'
def agent(compiled=True):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark=True
    torch.manual_seed(1)
    cfg=cfg_to_dataclass(OmegaConf.create(dict(CFG,compile=compiled)))
    a=BatchedTDMPC2(cfg,cfg.drive_envs)
    a.load(torch.load(RUN/'checkpoints/step-01000000.pt',weights_only=False,map_location="cpu",mmap=True))
    a.model.eval().requires_grad_(False)
    return a
def jsonable(x):
    if isinstance(x,dict): return {str(k):jsonable(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)): return [jsonable(v) for v in x]
    if isinstance(x,np.ndarray):return jsonable(x.tolist())
    if isinstance(x,(np.integer,np.bool_)):return x.item()
    if isinstance(x,(np.floating,float)):return float(x) if np.isfinite(x) else None
    return x
def output(name,data):
    atomic_json(RAW/name,jsonable(data))
def pct(x): return float(np.mean(x)) if len(x) else None
def corr(x,y):
    return float(np.corrcoef(x,y)[0,1]) if len(x)>1 and np.std(x)>1e-10 and np.std(y)>1e-10 else None
