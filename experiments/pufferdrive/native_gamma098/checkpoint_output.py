"""Preserve the native trainer's full scheduled snapshots and its measured discount."""

import json
import os
from pathlib import Path
import re
import sys

OUT = Path(__file__).resolve().parent
WEIGHTS = OUT / "checkpoints/tdmpc2-seed-1"
STAGES = (500_000, 1_000_000, 2_000_000, 5_000_000, 10_000_000)


def keep_resume(step):
    dest = WEIGHTS / f"resume-step-{step:08d}.pt"
    if step in STAGES and not dest.exists():
        os.link(WEIGHTS / "resume.pt", dest)


def recover_logs():
    paths = (
        OUT / "logs/tdmpc2-seed-1.jsonl",
        OUT / "logs/tdmpc2-seed-1-episodes.jsonl",
        OUT / "evaluations/tdmpc2-seed-1-learning.jsonl",
    )
    if not any(p.exists() for p in paths):
        return
    step = 0
    if (WEIGHTS / "resume.pt").exists():
        import torch

        saved = torch.load(WEIGHTS / "resume.pt", map_location="cpu", weights_only=False, mmap=True)
        step = saved["step"]
        keep_resume(step)
    # Roll back only records written after the most recent committed checkpoint on a retry.
    for path in paths:
        if not path.exists():
            continue
        with path.open("r+b") as f:
            while True:
                pos = f.tell()
                line = f.readline()
                if not line:
                    break
                if not line.endswith(b"\n") or json.loads(line)["env_steps"] > step:
                    f.truncate(pos)
                    break


def capture():
    for line in sys.stdin:
        print(line, end="", flush=True)
        factor = re.search(r"Discount factor:\s*([\d.eE+-]+)", line)
        if factor:
            actual = float(factor.group(1))
            path = OUT / "configs/runtime-discount.json"
            tmp = path.with_suffix(".tmp")
            tmp.write_text(
                json.dumps({"agent_discount": actual, "trainer_output": line.strip()}, indent=2) + "\n"
            )
            tmp.replace(path)
            if actual != 0.98:
                raise RuntimeError(f"Native TD-MPC2 constructed with unexpected discount {actual}")
        checkpoint = re.search(r"Saved tdmpc2-seed-1 checkpoint at ([\d,]+) environment steps", line)
        if checkpoint:
            keep_resume(int(checkpoint.group(1).replace(",", "")))


if __name__ == "__main__":
    if sys.argv[1:] == ["--recover"]:
        recover_logs()
    else:
        capture()
