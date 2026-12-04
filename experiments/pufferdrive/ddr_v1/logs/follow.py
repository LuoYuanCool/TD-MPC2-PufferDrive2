"""Complete and publish this server run if the interactive session disconnects."""

import fcntl
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile
import time


RUN = Path(__file__).resolve().parents[1]
PROJECT = RUN.parents[2]
SITE = Path("/home/liangshuang/TD-MPC2-PufferDrive2")
REPO = "LuoYuanCool/TD-MPC2-PufferDrive2"
GROUP = "tdmpc2-ddr-v1-10m"
GIT = ["git", "-c", "credential.helper=", "-c",
       "credential.helper=!/home/liangshuang/.local/bin/gh auth git-credential"]
GH = "/home/liangshuang/.local/bin/gh"
WEIGHTS = RUN / "checkpoints/tdmpc2-seed-1"
OUTPUTS = ["REPORT.md", "figures/native-learning-curves.png", "evaluations/summary.json",
           "evaluations/learning-curve.csv", "evaluations/per-scene-milestones.csv",
           "evaluations/reward-distributions.csv", "evaluations/training-component-means.csv",
           "evaluations/typical-traces.csv"]
os.environ.update(GIT_TERMINAL_PROMPT="0", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                  MKL_NUM_THREADS="1", MPLBACKEND="Agg", PYTHONUNBUFFERED="1")


def run(args, cwd=RUN, **kwargs):
    return subprocess.run(args, cwd=cwd, check=True, **kwargs)


def info(message):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), message, flush=True)


def publish():
    prefix = RUN.relative_to(PROJECT)
    summary = json.loads((RUN / "evaluations/summary.json").read_text())
    stages = {str(i) for i in (250000, 500000, 1000000, 2000000, 5000000, 10000000)}
    assert summary["env_steps"] == summary["updates"] == 10000000
    assert set(summary["milestones"]["DDR-v1"]) == stages
    assert all((RUN / fname).stat().st_size > 0 for fname in OUTPUTS)
    # Fresh checkout of the current upstream head. Other local branches, worktrees,
    # uncommitted work and existing user results never enter this commit.
    with tempfile.TemporaryDirectory(prefix="release-", dir=RUN / "logs") as tmp:
        work = Path(tmp)
        run([*GIT, "clone", "-q", "--local", str(SITE), str(work)])
        run([*GIT, "remote", "set-url", "origin", f"https://github.com/{REPO}.git"], work)
        run([*GIT, "fetch", "-q", "origin", "main"], work)
        run([*GIT, "switch", "-q", "--detach", "FETCH_HEAD"], work)
        for name in OUTPUTS:
            target = work / prefix / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(RUN / name, target)
        run([*GIT, "add", "--", *(str(prefix / f) for f in OUTPUTS)], work)
        changed = subprocess.run([*GIT, "diff", "--cached", "--quiet"], cwd=work).returncode
        if changed:
            run([*GIT, "diff", "--cached", "--check"], work)
            # Reuse the publication checkout's configured identity, including a repo-local one.
            identity = []
            for key in ("user.name", "user.email"):
                value = run([*GIT, "config", "--get", key], SITE, capture_output=True, text=True).stdout.strip()
                identity += ["-c", f"{key}={value}"]
            run([*GIT, *identity, "commit", "-qm", "Report the completed 10M DDR-v1 driving experiment"], work)
            run([*GIT, "push", "origin", "HEAD:refs/heads/main"], work)
        blob = run([*GIT, "rev-parse", f"HEAD:{prefix}/REPORT.md"], work,
                   capture_output=True, text=True).stdout.strip()
        reply = run([GH, "api", f"repos/{REPO}/contents/{prefix}/REPORT.md?ref=main"],
                    capture_output=True, text=True)
        verified = json.loads(reply.stdout)
        if verified["sha"] != blob:
            raise RuntimeError("Published report differs from the locally measured report")
        info(f"Verified {verified['html_url']}")
        run([*GIT, "fetch", "-q", "origin", "main"], SITE)
        # No local checkout is required for publication. Advance the server's clean mirror if possible.
        branch = run([*GIT, "branch", "--show-current"], SITE, capture_output=True, text=True).stdout.strip()
        dirty = run([*GIT, "status", "--porcelain"], SITE, capture_output=True).stdout
        if branch == "main" and not dirty:
            subprocess.run([*GIT, "merge", "--ff-only", "origin/main"], cwd=SITE)
        receipt = RUN / "logs/published.json"
        pending = receipt.with_suffix(".tmp")
        pending.write_text(json.dumps({"url": verified["html_url"], "report_blob": blob,
                                       "steps": summary["env_steps"], "time": time.time()}) + "\n")
        pending.replace(receipt)


def monitor():
    checked = set()
    failures = 0
    while True:
        try:
            for path in sorted((RUN / "evaluations").glob("step-*.json")):
                if path.name in checked:
                    continue
                rows = json.loads(path.read_text())["scenarios"]
                outside = [r for r in rows if r["start_goal_distance"] >= 2]
                clean = sum(bool(r["success"]) and not (r["collision_rate"] or r["offroad_rate"]) for r in outside)
                info(f"{path.stem}: {len(rows)} maps, {clean}/{len(outside)} outside safe arrivals")
                checked.add(path.name)
            pane = subprocess.run(["tmux", "list-panes", "-t", GROUP, "-F", "#{pane_dead}"],
                                  capture_output=True, text=True)
            alive = pane.returncode == 0 and "0" in pane.stdout.splitlines()
            if not alive:
                if (WEIGHTS / "final.pt").is_file() and (RUN / "evaluations/tdmpc2-seed-1.json").is_file():
                    if not (RUN / "REPORT.md").is_file():
                        info("Final weight and evaluation available. Finishing the measured report.")
                        run([str(PROJECT / ".venv/bin/python"), str(RUN / "report.py")])
                    publish()
                    return
                info("Training pane exited before final evaluation. Reopening the same checkpointed run.")
                shell = f"exec bash {shlex.quote(str(RUN / 'run.sh'))} >>{shlex.quote(str(RUN / 'logs/workflow.log'))} 2>&1"
                if pane.returncode:
                    run(["tmux", "new-session", "-d", "-s", GROUP, shell])
                else:
                    run(["tmux", "respawn-pane", "-t", GROUP, shell])
                failures += 1
            else:
                failures = 0
        except (OSError, RuntimeError, AssertionError, ValueError, subprocess.CalledProcessError) as err:
            info(f"Completion step will be retried: {err}")
            failures += 1
        time.sleep(min(900, 60 * 2 ** min(failures, 4)))


if __name__ == "__main__":
    with (RUN / "logs/follow.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        info("Watching the DDR-v1 formal run and final GitHub publication")
        monitor()
