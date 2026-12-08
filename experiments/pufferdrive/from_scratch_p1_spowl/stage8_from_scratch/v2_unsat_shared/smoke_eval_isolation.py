"""Restore a disposable 100K resume, evaluate in a child, and continue the live graph."""
from io import StringIO
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from common_v2 import DIRS, ROOT, SHARED, configure_device, native_ddr_library, write_json
from objective_v2 import check_bounds
from preflight_v2 import Rig
from runtime import actor_weight


if __name__ == "__main__":
    audit = json.loads((SHARED / "checkpoint_100k_audit.json").read_text())
    assert audit["strict_resume_pass"] and audit["updates"] == 99_000
    source = ROOT / DIRS["C"] / "checkpoints"
    temp_root = Path("/tmp/v2_unsat_isolation_smoke")
    made_root = not temp_root.exists()
    temp_root.mkdir(exist_ok=True)
    result_path = SHARED / "subprocess_eval_smoke.json"
    result = dict(status="RUNNING", resume_step=100_000, resume_updates=99_000)
    write_json(result_path, result)
    started = perf_counter()
    try:
        with TemporaryDirectory(dir=temp_root) as folder:
            path = Path(folder)
            checkpoint = path / "step-00100000.pt"
            resume = path / "resume-00100000.pt"
            shutil.copyfile(source / checkpoint.name, checkpoint)
            shutil.copyfile(source / resume.name, resume)
            configure_device()
            rig = Rig("C", resume=resume)
            try:
                assert rig.step == 100_000 and int(rig.actor.model.actor_update_count) == 99_000
                assert rig.planner.model is rig.actor.model
                rig.actor.terminal_weight.fill_(actor_weight(rig.step))
                assert float(rig.actor.terminal_weight) == .5
                history = StringIO()

                def tick(count):
                    values = rig.run.run_tick(rig.step, count, history)
                    rig.step += count
                    assert np.isfinite(values).all()
                    assert rig.env.measured_steps == rig.step
                    assert int(rig.actor.model.actor_update_count) == rig.step - 1000
                    actual_weight = float(rig.actor.terminal_weight)
                    assert actual_weight == float(np.float32(actor_weight(rig.step)))
                    check_bounds(rig.actor.model)

                # First three updates warm up CapturedUpdate. The fourth
                # creates the graph while the training environment remains live.
                tick(4)
                graph = rig.run.update.graph
                assert graph is not None and not rig.run.update.disabled
                trainer_library = native_ddr_library()
                installed = Path(trainer_library["path"]).stat()
                before = rig.step
                torch.cuda.synchronize()
                print(f"Live training graph ready at {before:,}. Starting isolated Safe MPPI evaluator.", flush=True)
                child = subprocess.run(
                    [sys.executable, "-u", "-X", "faulthandler", str(SHARED / "evaluate_v2.py"),
                     "--checkpoint", str(checkpoint), "--mode", "p1_safe_mppi",
                     "--output", str(path / "p1_safe_mppi"), "--smoke"],
                    check=True, cwd=ROOT,
                )
                assert child.returncode == 0 and rig.step == before
                evaluated = json.loads((path / "p1_safe_mppi/summary.json").read_text())
                assert evaluated["smoke"] and evaluated["all"]["scenes"] == 16
                evaluator_library = evaluated["native_ddr_library"]
                assert evaluator_library["path"] != trainer_library["path"]
                assert evaluator_library["inode"] != trainer_library["inode"]
                unchanged = Path(trainer_library["path"]).stat()
                assert (installed.st_ino, installed.st_size, installed.st_mtime_ns, installed.st_ctime_ns) == (
                    unchanged.st_ino, unchanged.st_size, unchanged.st_mtime_ns, unchanged.st_ctime_ns
                )
                assert rig.run.update.graph is graph
                print("Evaluator exited 0. Replaying the same training graph for 1,000 updates.", flush=True)
                while rig.step < before + 1000:
                    tick(min(rig.env.size, before + 1000 - rig.step))
                    if (rig.step - before) % 256 == 0:
                        print(f"Post-evaluation training {rig.step - before}/1000", flush=True)
                for optimizer in (rig.actor.optim, rig.actor.pi_optim):
                    assert {int(item["step"]) for item in optimizer.state.values()} == {100_004}
                assert rig.run.update.graph is graph and not rig.run.update.disabled
                assert rig.planner.model is rig.actor.model
                torch.cuda.synchronize()
                result.update(
                    child_exit_code=0, evaluation_scenes=evaluated["all"]["scenes"], graph_reused=True,
                    native_env_steps=rig.env.measured_steps, final_step=rig.step,
                    gradient_updates=int(rig.actor.model.actor_update_count),
                    after_eval_steps=rig.step-before, after_eval_updates=rig.step-before, nonfinite=0,
                    native_library_unchanged=True, trainer_library=trainer_library,
                    evaluator_library=evaluator_library,
                    w_term_before_resume=.5, w_term_end=float(rig.actor.terminal_weight),
                    log_std_min=float(rig.actor.model.log_std_min), log_std_dif=float(rig.actor.model.log_std_dif),
                )
            finally:
                rig.close()
        result.update(status="PASS", duration_seconds=perf_counter()-started)
    except BaseException as exc:
        result.update(status="FAIL", error=repr(exc), duration_seconds=perf_counter()-started)
        raise
    finally:
        if made_root:
            temp_root.rmdir()
        write_json(result_path, result)
