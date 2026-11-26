"""Use the baseline PPO and fixed native evaluator, with the existing target DDR stepper."""
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parent
PPO_NATIVE = ROOT.parent / "native_multiagent_ppo_10m"
TD_DDR = ROOT.parent / "native_multiagent_ddr_v1"
sys.path.insert(0, str(PPO_NATIVE))
import protocol_native as native
sys.path.insert(0, str(TD_DDR))
import native_reward_env as ddr


def training_environment():
    # The original bridge compiles into B/build. Use our directory, with the
    # original hook and bridge sources linked read-only as inputs.
    with patch.object(ddr, "B", ROOT):
        env = ddr.DenseBatch(native.ENV["drive_map_dir"], native.TRAIN_ENVS,
                             native.SEED, native.WORKERS)
    return env


def config(env):
    original = native.read(PPO_NATIVE / "configs/resolved.json")
    spec = native.config(env)
    if json.loads(json.dumps(spec)) != original:
        raise ValueError("Unexpected configuration difference from native PPO")
    parameters = native.read(ddr.PARAMS)
    if (len(parameters) != 29 or
            parameters != native.read(TD_DDR / "configs/resolved.json")["original_ddr_parameters"]):
        raise ValueError("DDR parameters differ from the validated model")
    if env.dense.life.shape != (native.TRAIN_ENVS, env.dense.lib.reward_life_size()):
        raise ValueError("The target reward histories do not cover all native scenes")
    np.testing.assert_array_equal(np.frombuffer(env.dense.params, dtype=np.float32),
                                  np.array(list(parameters.values()), dtype=np.float32))
    return dict(spec, reward="DDR-v1 target only", evaluation_return="PufferDrive native",
                ddr_parameters=parameters, ddr_columns=list(env.columns),
                ddr_history_shape=list(env.dense.life.shape), source_ppo=str(PPO_NATIVE))


def evaluate(model, background, step):
    # The original fixed evaluator constructs plain native MixedBatch instances.
    # Redirect only the output path, in this process.
    with patch.object(native, "ROOT", ROOT):
        return native.evaluate(model, background, step)
