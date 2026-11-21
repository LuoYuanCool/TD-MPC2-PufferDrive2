"""Per-transition DDR telemetry plus checkpoint-consistent log offsets."""

import json
import os

import numpy as np


class RewardStepLog:
    def __init__(self, root, env, step):
        self.columns = env.reward_columns
        layout = root / "configs" / "reward-columns.json"
        names = list(self.columns)
        if layout.exists() and json.loads(layout.read_text()) != names:
            raise ValueError("DDR step log schema differs from the checkpoint")
        layout.write_text(json.dumps(names, indent=2) + "\n")
        path = root / "logs" / "reward-steps.f32"
        self.file = path.open("r+b" if path.exists() else "w+b", buffering=1024 * 1024)
        self.file.seek(0, os.SEEK_END)
        offset = step * len(names) * np.dtype("<f4").itemsize
        if self.file.tell() < offset:
            raise IOError("DDR step log ends before the saved checkpoint")
        self.file.seek(offset)
        self.file.truncate()
        self.totals = np.zeros(len(names), np.float64)
        self.count = 0

    def add(self, components):
        self.file.write(components.astype("<f4", copy=False).tobytes())
        self.totals += components.sum(axis=0, dtype=np.float64)
        self.count += len(components)

    def collect(self):
        mean = self.totals / max(1, self.count)
        self.totals.fill(0)
        self.count = 0
        self.file.flush()
        return {f"ddr_{name}_mean": float(value) for name, value in zip(self.columns, mean)}

    def sync(self):
        self.file.flush()
        os.fsync(self.file.fileno())


def restore_log_positions(files, offsets):
    for key, file in files.items():
        position = offsets.get(key, 0)
        file.seek(0, os.SEEK_END)
        if file.tell() < position:
            raise IOError(f"Driving {key} log ends before the checkpoint")
        file.seek(position)
        file.truncate()


def write_validation(path, step, rows, reward_mode):
    result = {"env_steps": step, "reward_mode": reward_mode, "episodes": len(rows), "scenarios": rows}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n")
    tmp.replace(path)
