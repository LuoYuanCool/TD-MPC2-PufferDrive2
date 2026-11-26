from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[2]
HISTORY = ROOT.parent / "migration_fixed/h3-10000000-steps"
PUFFER = PROJECT.parent / "pufferdrive/PufferDrive"
PPO = PUFFER.parent / "experiments/ppo_continuous_baseline"
STAGES = (500_000, 1_000_000, 2_000_000, 5_000_000, 10_000_000)
# Official TD-MPC2 was designed to be launched with its tdmpc2/ directory on sys.path.
sys.path.insert(0, str(PROJECT / "tdmpc2"))
sys.path.append(str(PPO))
