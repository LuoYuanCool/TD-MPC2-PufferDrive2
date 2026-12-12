"""Publish the completed C_v4 experiment and the interrupted C_v3-B record to the existing release branch."""
import argparse
import filecmp
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit


SRC = Path(__file__).resolve().parent.parent
RELEASE = Path("/home/liangshuang/TD-MPC2-PufferDrive2-phys-bptt")
PREFIX = Path("experiments/pufferdrive/shared_param_spowl_selfplay")
BRANCH = "feature/phys-bptt"
LIMIT = 5_000_000
B_DIR = "C_v3_b_event_reward"
CONFIGS = ("configs/*.json", "configs/*.yaml", "configs/*.yml", "configs/*.toml")
RULES = {
    "C_v4": ("*.py", "*.sh", "*.c", "*.h", *CONFIGS, "REPORT_CV4.md", "RUN.md", "learning_curve.csv",
             "summary.json", "reports/*.json", "reports/*.md", "figures/*.png", "figures/*.svg",
             "smoke/logs/complete.json", "logs/complete.json"),
    B_DIR: ("*.py", "*.sh", "*.c", "*.h", "REPORT_CV3_B_PARTIAL.md", "cv3_b_partial_summary.json",
            *CONFIGS, "checks/event_reward.json", "checks/actor_drift_A10M.json",
            "B1_event_pid/configs/*.json", "B2_event_no_actor_cost/configs/*.json",
            "figures/*.png", "figures/*.svg"),
}


def git(*args, capture=True, check=True):
    return subprocess.run(["git", "-C", str(RELEASE), *args], check=check, text=True, capture_output=capture)


def command_output(*args):
    return git(*args).stdout.strip()


def check_release():
    if Path(command_output("rev-parse", "--show-toplevel")) != RELEASE:
        raise RuntimeError("Release worktree differs from configured worktree")
    if command_output("branch", "--show-current") != BRANCH:
        raise RuntimeError(f"Release worktree must already have {BRANCH} checked out")
    for flag in ([], ["--push"]):
        url = command_output("remote", "get-url", *flag, "origin")
        if url.startswith("git@github.com:"):
            host, repo = "github.com", url.split(":", 1)[1]
        else:
            parsed = urlsplit(url)
            host, repo = parsed.hostname, parsed.path.lstrip("/")
            if parsed.scheme not in ("https", "ssh"):
                raise ValueError("Unexpected origin scheme")
        if host != "github.com" or repo.removesuffix(".git").lower() != "luoyuancool/td-mpc2-pufferdrive2":
            raise ValueError("Origin is not the intended GitHub repository")
    if command_output("status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError("Release worktree contains tracked/staged changes; left them intact")
    if git("rev-parse", "--verify", "-q", "MERGE_HEAD", check=False).returncode == 0:
        raise RuntimeError("Release worktree has an unfinished merge")


def manifest():
    cv4 = SRC / "C_v4"
    final_report = cv4 / "REPORT_CV4.md"
    complete = cv4 / "logs/complete.json"
    summary = cv4 / "summary.json"
    if not all(p.is_file() for p in (complete, summary, final_report, cv4/"learning_curve.csv")):
        raise RuntimeError("Final report, evaluation summary, learning curve and completed training are required for release")
    with complete.open() as f:
        completion = json.load(f)
    if completion["gradient_updates"] != 5_000_000 or completion["training_world_steps"] != 5_000_000:
        raise RuntimeError("Five million formal training world steps and updates are required for release")
    with summary.open() as f:
        evaluation = json.load(f)
    if evaluation["pending"] or "5000000" not in evaluation["nodes"]:
        raise RuntimeError("Final evaluation modes are incomplete")
    selected, oversized = [], []
    for area, patterns in RULES.items():
        folder = SRC / area
        for pattern in patterns:
            for p in sorted(folder.glob(pattern)):
                if not p.is_file() or p.resolve() != p or p.name.startswith("."):
                    continue
                if any(word in p.name.lower() for word in ("private_key", "secret", "credential", "token")):
                    continue
                if p.stat().st_size > LIMIT:
                    if p.suffix.lower() in (".py", ".c", ".h", ".sh", ".md"):
                        raise ValueError(f"Review unusually large source or document {p.relative_to(SRC)}")
                    oversized.append(p.relative_to(SRC))
                    continue
                selected.append(p.relative_to(SRC))
    return sorted(set(selected)), sorted(set(oversized))


def install(files, remote_commit):
    remote_changed = set(command_output("diff", "--name-only", f"HEAD...{remote_commit}", "--", str(PREFIX)).splitlines())
    changed = []
    for rel in files:
        src, dest = SRC / rel, RELEASE / PREFIX / rel
        tracked_rel = str(PREFIX / rel)
        if tracked_rel in remote_changed:
            exists = git("cat-file", "-e", f"{remote_commit}:{tracked_rel}", check=False).returncode == 0
            if not exists:
                raise RuntimeError(f"Remote deleted a selected release path; manual resolution needed for {rel}")
            remote_blob = subprocess.run(["git", "-C", str(RELEASE), "show", f"{remote_commit}:{tracked_rel}"],
                                         check=True, capture_output=True).stdout
            if remote_blob != src.read_bytes():
                raise RuntimeError(f"Remote contains a different version of selected experiment file {rel}; review before publishing")
        if dest.resolve() != dest:
            raise ValueError(f"Release destination traverses a symlink: {rel}")
        if dest.exists():
            if not dest.is_file():
                raise ValueError(f"Destination must be a regular file: {rel}")
            if filecmp.cmp(src, dest, shallow=False):
                continue
            tracked = git("ls-files", "--error-unmatch", "--", str(PREFIX / rel), check=False)
            if tracked.returncode:
                raise RuntimeError(f"Refusing to replace different untracked release file {rel}")
        changed.append((src, dest))
    for src, dest in changed:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=dest.parent, delete=False) as stream:
            tmp = Path(stream.name)
            try:
                with src.open("rb") as inf:
                    shutil.copyfileobj(inf, stream)
                stream.flush()
                os.fchmod(stream.fileno(), stat.S_IMODE(src.stat().st_mode) & 0o755)
            except BaseException:
                tmp.unlink(missing_ok=True)
                raise
        os.replace(tmp, dest)
    # Explicit paths also cover pre-existing identical untracked files.
    git("add", "-f", "--", *(str(PREFIX / f) for f in files), capture=False)


def main(dry_run=False):
    check_release()
    files, skipped = manifest()
    print(f"Release branch {BRANCH}; selected {len(files)} files", flush=True)
    for rel in skipped:
        print(f"Kept over-5MB artifact on server: {rel}", flush=True)
    if dry_run:
        print("\n".join(map(str, files)))
        return
    git("fetch", "origin", BRANCH, capture=False)
    fetched = command_output("rev-parse", "FETCH_HEAD")
    # Commit local additions first, then merge the fetched remote revision. Concurrent edits
    # on the two sides reach normal three-way conflict detection instead of overwriting GitHub.
    install(files, fetched)
    git("diff", "--cached", "--check", capture=False)
    if git("diff", "--cached", "--quiet", check=False).returncode == 1:
        git("commit", "-m", "Add from-scratch conditioned C_v4 self-play and C_v3-B results", capture=False)
    if git("merge-base", "--is-ancestor", fetched, "HEAD", check=False).returncode != 0:
        git("merge", "--no-edit", fetched, capture=False)
    git("push", "origin", f"HEAD:refs/heads/{BRANCH}", capture=False)
    head = command_output("rev-parse", "HEAD")
    if command_output("ls-remote", "--heads", "origin", f"refs/heads/{BRANCH}").split()[0] != head:
        raise RuntimeError("Remote branch moved after push; verify before republishing")
    print(f"Published {head} to https://github.com/LuoYuanCool/TD-MPC2-PufferDrive2/tree/{BRANCH}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="list selected files after completion without fetching or changing Git")
    main(parser.parse_args().dry_run)
