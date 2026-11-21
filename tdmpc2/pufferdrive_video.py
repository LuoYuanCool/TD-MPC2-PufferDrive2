import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from common.seed import set_seed
from envs.pufferdrive import ScenarioBatch
from tdmpc2 import TDMPC2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    label = f"tdmpc2-seed-{args.seed}"
    config = SimpleNamespace(**json.loads((output / "configs" / f"{label}.json").read_text()))
    if getattr(config, "drive_adapter_version", None) != ScenarioBatch.adapter_version:
        raise ValueError("Render the checkpoint with its original PufferDrive adapter")
    config.compile = False
    config.obs_shape = {name: tuple(shape) for name, shape in config.obs_shape.items()}
    set_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    agent = TDMPC2(config)
    agent.load(str(output / "checkpoints" / label / "final.pt"))
    map_id = json.loads((output / "configs" / "validation-map-ids.json").read_text())[0]
    resources = (Path.cwd() / "resources").resolve()
    with TemporaryDirectory(dir=output / "videos") as directory:
        temp = Path(directory)
        (temp / "resources").symlink_to(resources, target_is_directory=True)
        previous = Path.cwd()
        os.chdir(temp)
        batch = ScenarioBatch(config.drive_validation_dir, config.drive_num_maps, 1, config.drive_eval_seed)
        try:
            batch.reset([map_id])
            durations = []
            for step in range(batch.max_episode_steps):
                batch.render()
                start = perf_counter()
                action = agent.act(torch.from_numpy(batch.obs[0]), t0=step == 0, eval_mode=True)
                durations.append((perf_counter() - start) * 1000)
                _, _, term, trunc = batch.step(action.numpy()[None])
                if term[0] or trunc[0]:
                    batch.render()
                    break
        finally:
            batch.close()
            os.chdir(previous)
        videos = list(temp.glob("*.mp4"))
        if len(videos) != 1 or videos[0].stat().st_size == 0:
            raise RuntimeError(f"The PufferDrive renderer did not produce a video for {label}")
        videos[0].replace(output / "videos" / f"{label}.mp4")
    valid = durations[min(5, len(durations) - 1):]
    latency = dict(map_id=map_id, steps=len(durations),
                   single_scenario_mean_ms=float(np.mean(valid)), single_scenario_p95_ms=float(np.percentile(valid, 95)))
    (output / "evaluations" / f"{label}-single-scenario-latency.json").write_text(json.dumps(latency, indent=2) + "\n")


if __name__ == "__main__":
    main()
