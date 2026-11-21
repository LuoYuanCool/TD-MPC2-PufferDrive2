import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from pufferlib import pufferl
from pufferlib.ocean.benchmark.evaluator import Evaluator
from pufferlib.ocean.drive import binding

from common.seed import set_seed
from trainer.pufferdrive import BatchedTDMPC2


class PlannedActions(torch.distributions.Normal):
    def sample(self, sample_shape=torch.Size()):
        return self.loc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    label = f"tdmpc2-seed-{args.seed}"
    cfg = SimpleNamespace(**json.loads((output / "configs" / f"{label}.json").read_text()))
    cfg.obs_shape = {key: tuple(value) for key, value in cfg.obs_shape.items()}
    # The standalone benchmark only needs the planner, so it uses the same model
    # and MPPI calculation without constructing a graph for optimizer updates.
    cfg.compile = False
    set_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    with patch("sys.argv", ["puffer", "--env.action-type", "continuous", "--rnn-name", "None",
                            "--eval.map-dir", cfg.drive_validation_dir, "--eval.human-replay-eval", "True",
                            "--eval.render-human-replay-eval", "False"]):
        drive_cfg = pufferl.load_config("puffer_drive")
    evaluator = Evaluator(drive_cfg)
    count = drive_cfg["eval"]["num_eval_agents"]
    ids = json.loads((output / "configs" / "validation-map-ids.json").read_text())[:count]
    with patch.object(binding, "shared", return_value=(list(range(count + 1)), ids, count)):
        env = pufferl.load_env("puffer_drive", evaluator.hr_eval_config)
    evaluator.hr_env = env
    agent = BatchedTDMPC2(cfg, count)
    agent.load(str(output / "checkpoints" / label / "final.pt"))
    first = torch.ones(count, dtype=torch.bool, device=agent.device)
    original_step = env.step

    def step(actions, **kwargs):
        result = original_step(actions, **kwargs)
        first.copy_(torch.as_tensor(result[2] | result[3], device=first.device))
        return result

    env.step = step

    class Policy:
        @torch.no_grad()
        def forward_eval(self, observations, state):
            actions, mean = agent._plan_batch(observations, first, agent.plan_mean, True)
            agent.plan_mean.copy_(mean)
            return PlannedActions(actions, torch.ones_like(actions)), None

    try:
        evaluator.rollout(Policy(), mode="human_replay")
        stats = dict(evaluator.human_replay_stats)
    finally:
        env.close()
    if not stats.get("n"):
        raise RuntimeError("Official Human Replay evaluator returned no episodes")
    (output / "evaluations" / f"{label}-official-human-replay.json").write_text(
        json.dumps(dict(seed=args.seed, maps=ids, metrics=stats), indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
