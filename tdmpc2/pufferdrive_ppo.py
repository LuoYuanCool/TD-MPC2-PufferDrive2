import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import pufferlib
from pufferlib import pufferl
from pufferlib.ocean.drive import binding

from common.seed import set_seed
from envs.pufferdrive import ScenarioBatch
from trainer.pufferdrive import atomic_save, evaluate, summary, write_jsonl


class PPOEnvironment(pufferlib.PufferEnv):
    single_observation_space = ScenarioBatch.observation_space
    single_action_space = ScenarioBatch.action_space
    max_road_objects = binding.MAX_ROAD_SEGMENT_OBSERVATIONS
    max_partner_objects = binding.MAX_AGENTS - 1
    partner_features = binding.PARTNER_FEATURES
    road_features = binding.ROAD_FEATURES
    ego_features = binding.EGO_FEATURES_CLASSIC

    def __init__(self, map_dir, map_count, size, seed):
        self.batch = ScenarioBatch(map_dir, map_count, size, seed, workers=16)
        self.num_agents = self.agents_per_batch = size
        self.returns = np.zeros(size, dtype=np.float64)
        self.lengths = np.zeros(size, dtype=np.int32)
        super().__init__()

    def reset(self, seed=None):
        self.observations[:] = self.batch.reset()
        self.terminals[:] = self.truncations[:] = False
        self.returns[:] = self.lengths[:] = 0
        return self.observations, []

    def step(self, actions):
        _, rewards, terminals, truncations = self.batch.step(actions)
        self.rewards[:] = rewards
        self.terminals[:] = terminals
        self.truncations[:] = truncations
        self.returns += self.rewards
        self.lengths += 1
        info = []
        for i in np.flatnonzero(self.terminals | self.truncations):
            stats = self.batch.metrics(i)
            stats.pop("scenario_id")
            stats.update(episode_return=float(self.returns[i]), episode_length=int(self.lengths[i]))
            info.append(stats)
            self.batch.reset_slot(i)
            self.returns[i] = self.lengths[i] = 0
        self.observations[:] = self.batch.obs
        return self.observations, self.rewards, self.terminals, self.truncations, info

    def close(self):
        self.batch.close()


class PPOHistory:
    def __init__(self, label, output):
        self.run_id = label
        self.file = (output / "logs" / f"{label}.jsonl").open("a", buffering=1)

    def log(self, metrics, step):
        write_jsonl(self.file, dict(env_steps=step, **metrics))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    seed = args.seed
    label = f"ppo-seed-{seed}"
    with patch("sys.argv", ["puffer", "--rnn-name", "None"]):
        config = pufferl.load_config("puffer_drive")
    matched = json.loads((output / "configs" / "tdmpc2-seed-1.json").read_text())
    if matched.get("drive_adapter_version") != ScenarioBatch.adapter_version:
        raise ValueError("Matched PPO requires a run produced by the current PufferDrive adapter")
    evaluation = SimpleNamespace(**matched)
    eval_ids = json.loads((output / "configs" / "validation-map-ids.json").read_text())
    log = PPOHistory(label, output)
    size = 250
    budget = matched["steps"]
    if budget % 10_000:
        raise ValueError("The matched PPO budget must be a multiple of its 10,000-step rollout batch")
    config["env"].update(action_type="continuous", control_mode="control_sdc_only", goal_behavior=2,
                         termination_mode=0, num_agents=size, map_dir=matched["drive_map_dir"])
    config["train"].update(seed=seed, total_timesteps=budget, batch_size=10_000, rollout_horizon=40,
                           minibatch_size=2_000, max_minibatch_size=2_000, checkpoint_interval=10,
                           data_dir=str(output / "checkpoints"))
    config["eval"].update(self_play_eval=False, human_replay_eval=False, wosac_realism_eval=False,
                          render_self_play_eval=False)
    (output / "configs" / f"{label}.json").write_text(json.dumps(config, indent=2) + "\n")
    final = output / "checkpoints" / f"{label}.pt"
    final_eval = output / "evaluations" / f"{label}.json"
    if final.is_file() and final_eval.is_file():
        return

    set_seed(seed)
    env = PPOEnvironment(matched["drive_map_dir"], matched["drive_num_maps"], size, seed)
    policy = pufferl.load_policy(config, env, "puffer_drive")
    trainer = pufferl.PuffeRL(dict(**config["train"], env="puffer_drive", eval=config["eval"]),
                              env, policy, log, full_args=config)
    checkpoint_dir = output / "checkpoints" / f"puffer_drive_{label}"
    resume = checkpoint_dir / "trainer_state.pt"
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=False)
        policy.load_state_dict(torch.load(checkpoint_dir / state["model_name"], weights_only=True))
        trainer.optimizer.load_state_dict(state["optimizer_state_dict"])
        trainer.global_step = trainer.last_log_step = state["global_step"]
        trainer.epoch = trainer.scheduler.last_epoch = state["update"]
        print(f"Resuming {label} at {trainer.global_step:,} environment steps", flush=True)

    @torch.no_grad()
    def act(obs, first):
        logits, _ = policy.forward_eval(torch.as_tensor(obs, device="cuda"), {})
        return logits.sample().clamp(-1, 1).cpu().numpy()

    with (output / "evaluations" / f"{label}-learning.jsonl").open("a", buffering=1) as eval_file:
        while trainer.global_step < budget:
            torch.compiler.cudagraph_mark_step_begin()
            trainer.evaluate()
            torch.compiler.cudagraph_mark_step_begin()
            trainer.train()
            if trainer.global_step % matched["eval_freq"] == 0:
                rows = evaluate(act, evaluation, eval_ids[:matched["eval_episodes"]])
                write_jsonl(eval_file, dict(env_steps=trainer.global_step, scenarios=len(rows), **summary(rows)))
        step, elapsed = trainer.global_step, trainer.uptime
        trainer.close()
        log.file.close()
    atomic_save(dict(model=policy.state_dict(), step=step, elapsed_seconds=elapsed), final)
    rows = evaluate(act, evaluation, eval_ids)
    final_eval.write_text(json.dumps(dict(seed=seed, env_steps=step, episodes=len(rows),
                                         metrics=summary(rows), scenarios=rows), indent=2) + "\n")


if __name__ == "__main__":
    main()
