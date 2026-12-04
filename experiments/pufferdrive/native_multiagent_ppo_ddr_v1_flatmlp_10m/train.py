from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"diagnostics_tdmpc2_10m_stage2"))
from feedforward_ppo import train

if __name__=="__main__":
    raise SystemExit(0 if train(ROOT,"p2") else 75)
