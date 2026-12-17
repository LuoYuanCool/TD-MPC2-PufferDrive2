from pathlib import Path
import os, sys
import torch
import numpy as np
import pandas as pd
OUT=Path(__file__).resolve().parent
PROJ=Path('/home/liangshuang/tdmpc2')
EXP=PROJ/'experiments/pufferdrive/shared_param_spowl_selfplay'
ROOT=EXP/'C_v12'
sys.path[:0]=[str(OUT.parent/'cpu_diagnostics'),str(PROJ/'tdmpc2'),str(EXP),str(EXP/'C_v6')]
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
import inputs,network,tail
