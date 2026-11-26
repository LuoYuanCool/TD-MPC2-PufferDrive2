"""Use the archived evaluators with read-only DDR and incident instrumentation."""
import argparse
import json
import sys
from time import perf_counter
from unittest.mock import patch

from migration_inputs import BASE, ROOT, STRUCT, FLAT, P0, NATIVE, SEED, checkpoint, observation, schedule

sys.path.insert(0, str(STRUCT))
from structured_agent import (BatchedTDMPC2, DenseBatch, configuration, initialize,
                              layout_for_loading, load, make_agent, np, torch)
from offline_common import config as native_td_config, evaluate as evaluate_td
from mixed_env import NATIVE_CONFIG, PPO_CHECKPOINT
from trips import Trips
import validation


class MeasuredBatch(DenseBatch):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.dense_step = self.dense.step_scenes
        self.dense.step_scenes = self.check_executed_actions
        self.action_checks = np.zeros(self.size, dtype=np.int64)
        self.initial_observation = self.obs.copy()
        self.initial_background = [env.observations.copy() for env in self.envs]

    def check_executed_actions(self, ptrs, size, targets, enabled_pointer, *args):
        # MixedBatch has assigned the background controls, then the learner's
        # controls to the chosen target slot. Check the actual input to native C.
        lanes = np.flatnonzero(self.enabled)
        buffer_actions = np.stack([self.envs[i].actions[self.targets[i]] for i in lanes])
        if not np.array_equal(buffer_actions, self.policy_action[lanes]):
            raise RuntimeError("Native C did not receive the learner's target action")
        self.action_checks[lanes] += 1
        return self.dense_step(ptrs, size, targets, enabled_pointer, *args)

    def step(self, target_actions, enabled):
        self.enabled = enabled
        self.policy_action = target_actions
        return super().step(target_actions, enabled)


class MeasuredTrips(Trips):
    def __init__(self, env):
        import hashlib
        super().__init__(env)
        self.ddr = np.zeros(env.size)
        self.previous = np.zeros(env.size, dtype=np.int32)
        self.starts = np.zeros((env.size, 2), dtype=np.int32)
        self.initial = [
            hashlib.sha256(env.initial_background[i].tobytes() + env.initial_observation[i].tobytes()).hexdigest()
            for i in range(env.size)
        ]

    def observe(self, env, enabled):
        super().observe(env, enabled)
        self.ddr += np.where(enabled, env.dense.components[:, env.ix["training_reward"]], 0)
        event = env.stats["event"]
        for k in (1, 2):
            self.starts[:, k-1] += enabled & (event == k) & (self.previous != k)
        self.previous[enabled] = event[enabled]

    def result(self, env, slot, terminated, truncated):
        row = super().result(env, slot, terminated, truncated)
        length = row["episode_length"]
        if env.action_checks[slot] != length:
            raise RuntimeError("Missing action checks")
        return dict(row, ddr_episode_return=float(self.ddr[slot]),
                    collision_events=int(self.starts[slot, 0]), offroad_events=int(self.starts[slot, 1]),
                    arrival_time_seconds=length*NATIVE_CONFIG["env"]["dt"] if row["success"] else None,
                    verified_target_steps=int(env.action_checks[slot]), initial_obs_sha256=self.initial[slot])


def measured_td(model, step):
    initialize()
    saved = load(checkpoint(model, step))
    if (saved["step"], saved["updates"]) != (step, step):
        raise ValueError("Wrong TD-MPC2 training point")
    if model.startswith("struct"):
        cfg, _ = configuration()
        agent = make_agent(cfg, layout_for_loading(saved["native_layout"]), training=False)
    else:
        cfg = native_td_config(ROOT)
        agent = BatchedTDMPC2(cfg, cfg.drive_envs)
    agent.load(saved)
    with patch.object(validation, "MixedBatch", MeasuredBatch), patch.object(validation, "Trips", MeasuredTrips):
        return evaluate_td(ROOT, agent, cfg, None, f"{model}-{step:08d}", "ego_steps", step,
                           "Actor-only" if model.endswith("actor") else "MPPI")


def measured_ppo(model, step):
    sys.path.insert(0, str(BASE/"diagnostics_tdmpc2_10m_stage2"))
    from feedforward_ppo import FeedForwardTarget, native
    native.initialize()
    torch.backends.cudnn.deterministic = True
    driver_env = native.MixedBatch(native.ENV["drive_validation_dir"], 1, SEED, native.ENV["drive_workers"],
                                   map_ids=native.MAPS[:1], evaluation=True)
    try:
        with torch.random.fork_rng(devices=[0]):
            driver = driver_env.envs[0]
            agent = (FeedForwardTarget(driver, "p1") if model == "p1" else native.target_network(driver)).to(native.DEVICE)
        saved = load(checkpoint(model, step))
        if saved["ego_steps"] != step:
            raise ValueError("Wrong PPO training point")
        agent.load_state_dict(saved["model"])
        with (patch.object(native, "ROOT", ROOT),
              patch.object(native, "MixedBatch", MeasuredBatch),
              patch.object(native, "Trips", MeasuredTrips)):
            return native.evaluate(agent, driver_env.network, step)
    finally:
        driver_env.close()


def installed_protocol():
    read = lambda p: json.loads(p.read_text())
    baseline = read(NATIVE/"configs/resolved.json")
    ids = read(NATIVE/"configs/validation-map-ids.json")
    from native_reward_env import PARAMS
    reward = read(PARAMS)
    assert len(ids) == len(set(ids)) == 256 and len(reward) == 29
    assert baseline["pufferdrive"] == dict(NATIVE_CONFIG["env"], map_dir=baseline["tdmpc2"]["drive_map_dir"])
    assert baseline["validation_termination_mode"] == 0 and baseline["tdmpc2"]["drive_eval_seed"] == SEED
    for run in (STRUCT, FLAT):
        c = read(run/"configs"/("extension.json" if run == FLAT else "resolved.json"))
        assert c["original_ddr_parameters"] == reward
        assert c["ppo_weights" if run==FLAT else "ppo_checkpoint"] == str(PPO_CHECKPOINT)
        for name in ("drive_map_dir", "drive_validation_dir", "drive_eval_seed", "drive_envs", "drive_workers"):
            assert c["tdmpc2"][name] == baseline["tdmpc2"][name]
    for run in (BASE/"native_multiagent_ppo_ddr_v1_nolstm_10m", P0):
        c = read(run/"configs/resolved.json")
        assert c["ddr_parameters"] == reward and c["background_checkpoint"] == str(PPO_CHECKPOINT)
        assert c["env"] == baseline["pufferdrive"] and c["evaluation_dir"] == baseline["tdmpc2"]["drive_validation_dir"]
        assert c["evaluation_seed"] == SEED and c["evaluation_envs"] == baseline["tdmpc2"]["drive_envs"]
    for run in (STRUCT, FLAT, P0, BASE/"native_multiagent_ppo_ddr_v1_nolstm_10m"):
        assert read(run/"configs/validation-map-ids.json") == ids
    validation.atomic_json(ROOT/"protocol.json", dict(evaluation_seed=SEED, map_ids=ids, outside_goal=224,
        background_checkpoint=str(PPO_CHECKPOINT), background_action="tanh(mean)", environment=NATIVE_CONFIG["env"],
        evaluation_termination_mode=0, training_reward_parameters=reward, ddr_observer="original DenseBatch",
        dt_seconds=NATIVE_CONFIG["env"]["dt"], gpu=torch.cuda.get_device_name()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", nargs="?")
    p.add_argument("step", nargs="?", type=int)
    a = p.parse_args()
    if not a.model:
        installed_protocol()
        return
    if (a.model, a.step) not in set(schedule()):
        p.error("No archived checkpoint and evaluation at this point")
    tag = f"{a.model}-{a.step:08d}"
    dest = observation(a.model, a.step)
    if dest.is_file() and dest.with_suffix(".json").is_file():
        return
    # Both existing evaluators write their normal filenames to a temporary local
    # evaluations directory. Move completed files to the model-qualified names.
    (ROOT/"evaluations").mkdir(exist_ok=True)
    (ROOT/"configs").mkdir(exist_ok=True)
    src = ROOT/"evaluations"/(f"step-{a.step:08d}.json" if a.model.startswith("p") else tag+".json")
    src.unlink(missing_ok=True)
    started = perf_counter()
    if a.model.startswith("p"):
        measured_ppo(a.model, a.step)
    else:
        measured_td(a.model, a.step)
    enriched = json.loads(src.read_text())
    enriched["supplement_seconds"] = perf_counter() - started
    enriched["gpu_peak_torch_allocated_bytes"] = torch.cuda.max_memory_allocated()
    enriched["gpu_peak_torch_reserved_bytes"] = torch.cuda.max_memory_reserved()
    validation.atomic_json(dest.with_suffix(".json"), enriched)
    src.with_suffix(".csv").replace(dest)
    src.unlink()
    print(f"Measured {tag}", flush=True)


if __name__ == "__main__":
    main()
