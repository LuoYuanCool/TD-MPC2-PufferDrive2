#!/usr/bin/env python3
"""Render the exact executed actions of a recorded driving evaluation."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "tdmpc2"))

from envs.pufferdrive import ScenarioBatch
from analyze_online import DRIVING_DISTANCE


def choose_scene(rows):
    outside = [r for r in rows if not r["starts_inside_goal_radius"]]
    driving = [r for r in outside if r["start_goal_distance"] >= DRIVING_DISTANCE]
    return max(driving or outside or rows, key=lambda r: (
        r["clean_goal"], r["learnable_goal"], not (r["collision_rate"] or r["offroad_rate"]),
        r["route_completion"] * r["start_goal_distance"], r["episode_length"],
    ))


def render(output, seed, evaluation, video_name):
    label = f"tdmpc2-seed-{seed}"
    config = json.loads((output / "configs" / f"{label}.json").read_text())
    rows = json.loads(evaluation.read_text())["scenarios"]
    scene = choose_scene(rows)
    maps = Path(config["drive_validation_dir"])
    repository = maps.parents[3]
    video_dir = output / "videos"
    video_dir.mkdir(exist_ok=True)
    video = video_dir / video_name
    with TemporaryDirectory(dir=video_dir) as directory:
        temp = Path(directory)
        (temp / "resources").symlink_to(repository / "resources", target_is_directory=True)
        previous = Path.cwd()
        os.chdir(temp)
        simulator = ScenarioBatch(maps, config["drive_num_maps"], 1, config["drive_eval_seed"])
        returned = 0.0
        try:
            simulator.reset([scene["map_id"]])
            simulator.render()
            for i, action in enumerate(scene["actions"], 1):
                _, reward, terminated, truncated = simulator.step([action])
                returned += float(reward[0])
                simulator.render()
                if terminated[0] or truncated[0]:
                    break
            assert i == scene["episode_length"] and bool(terminated[0]) == scene["terminated"]
            assert bool(truncated[0]) == scene["truncated"] and np.isclose(returned, scene["episode_reward"], atol=1e-6)
            assert simulator.metrics(0)["scenario_id"] == scene["scenario_id"]
        finally:
            simulator.close()
            os.chdir(previous)
        native_video = temp / f"{scene['scenario_id']}.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(native_video),
                        "-vf", "setpts=3*PTS", "-r", "30", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-threads", "4", "-movflags", "+faststart", str(video)], check=True)
    if video.stat().st_size == 0:
        raise RuntimeError("The driving video is empty")
    scene = {k: v for k, v in scene.items() if k != "actions"}
    scene["file"] = video.name
    scene["physics_seconds"] = i * .1
    video.with_suffix(".json").write_text(json.dumps(scene, indent=2) + "\n")
    return video


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--evaluation", type=Path)
    parser.add_argument("--video-name", default="tdmpc2-online-driving.mp4")
    args = parser.parse_args()
    output = args.output.resolve()
    evaluation = args.evaluation or output / "evaluations" / f"tdmpc2-seed-{args.seed}.json"
    print(render(output, args.seed, evaluation.resolve(), args.video_name))


if __name__ == "__main__":
    main()
