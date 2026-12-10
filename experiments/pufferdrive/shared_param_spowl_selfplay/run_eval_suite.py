"""Run the complete 4-track (5-mode) isolated evaluation suite for a checkpoint (A_10M, C_200000, or B_200000)."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common_sp import (
    B_DIR,
    C_DIR,
    EVAL_DIR,
    RESUME_10M,
    ensure_cache_env,
    ensure_output_dirs,
    gpu_snapshot,
)
from evaluate_tracks import ALL_TRACKS


def default_checkpoint(model_tag: str) -> Path:
    if model_tag == "A_10M":
        return RESUME_10M
    if model_tag == "C_200000":
        return C_DIR / "checkpoints/final.pt"
    if model_tag == "B_200000":
        return B_DIR / "checkpoints/final.pt"
    raise ValueError(f"Unknown model_tag: {model_tag}")


def run_suite(model_tag: str, checkpoint: Path | None = None, *, workers: int = 2, tracks=ALL_TRACKS):
    ensure_cache_env()
    ensure_output_dirs()
    ckpt = default_checkpoint(model_tag) if checkpoint is None else checkpoint
    assert ckpt.is_file(), f"Missing checkpoint: {ckpt}"

    # Determine which tracks save 64-scene diagnostic trajectories (zero extra sim!)
    diag_save_map = {}
    if model_tag == "A_10M":
        diag_save_map["homo_actor"] = EVAL_DIR / model_tag / "diag_trajs_64_homo_actor.pt"
        diag_save_map["target_spowl_bg_ppo"] = EVAL_DIR / model_tag / "diag_trajs_64_target_spowl_bg_ppo.pt"
    elif model_tag == "C_200000":
        diag_save_map["homo_actor"] = EVAL_DIR / model_tag / "diag_trajs_64_homo_actor.pt"

    jobs = []
    for track in tracks:
        out_json = EVAL_DIR / model_tag / f"{track}.json"
        diag_path = diag_save_map.get(track)
        if out_json.is_file() and (diag_path is None or diag_path.is_file()):
            print(f"[Suite SKIP] {model_tag}/{track} already exists", flush=True)
            continue
        jobs.append((track, out_json, diag_path))

    if not jobs:
        print(f"[Suite] All tracks complete for {model_tag}", flush=True)
        return

    snap = gpu_snapshot()
    free_mib = snap.get("memory_free_mib", 0.0)
    eff_workers = max(1, min(workers, int(max(free_mib - 5000.0, 0.0) // 2500.0) or 1))
    env_vars = {**os.environ, **ensure_cache_env()}
    print(f"[Suite {model_tag}] Launching {len(jobs)} tracks with workers={eff_workers} (free_mib={free_mib:.0f})", flush=True)

    def _run_one(idx: int, track: str, out_json: Path, diag_path: Path | None):
        if idx > 0 and idx < eff_workers:
            time.sleep(idx * 5.0)
        cmd = [
            sys.executable, "-u", "-X", "faulthandler",
            str(ROOT / "evaluate_tracks.py"),
            "--tag", model_tag,
            "--checkpoint", str(ckpt),
            "--track", track,
            "--output", str(out_json),
        ]
        if diag_path is not None:
            cmd += ["--save-diag-trajs", str(diag_path), "--diag-scenes", "64"]
        subprocess.run(cmd, env=env_vars, check=True)
        return track

    if eff_workers == 1 or len(jobs) == 1:
        for idx, (track, out_json, diag_path) in enumerate(jobs):
            _run_one(idx, track, out_json, diag_path)
    else:
        with ThreadPoolExecutor(max_workers=eff_workers) as ex:
            futs = [ex.submit(_run_one, idx, t, o, d) for idx, (t, o, d) in enumerate(jobs)]
            for fut in as_completed(futs):
                fut.result()
    print(f"[Suite DONE] {model_tag} all requested tracks finished!", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", required=True, choices=("A_10M", "C_200000", "B_200000"))
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    for m in args.models:
        run_suite(m, workers=args.workers)


if __name__ == "__main__":
    main()
