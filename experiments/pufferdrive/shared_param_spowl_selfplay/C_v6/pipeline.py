"""Single GPU queue. No optimization after the two scratch runs, no holdout selection."""
from datetime import datetime
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
LOG = ROOT / "logs"
ROUTES = ("Global", "Deadline")
CV5 = ROOT.parent / "C_v5"


def stamp(filename, data):
    tmp = filename.with_suffix(".writing")
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n")
    tmp.replace(filename)


def run(*command):
    cmd = list(map(str,command))
    text = " ".join(cmd)
    print(datetime.now().astimezone().isoformat(), text, flush=True)
    (LOG/"current_stage").write_text(text+"\n")
    for trial in range(3):
        with (LOG/"errors.log").open("a+") as f:
            f.seek(0,2)
            offset = f.tell()
            result = subprocess.run([sys.executable,"-B","-u",*cmd],cwd=ROOT,stderr=f)
            if result.returncode == 0:
                return
            f.seek(offset)
            tail = f.read()[-4096:]
        print(tail,flush=True)
        if trial == 2 or not any(s in tail.lower() for s in (
          "cuda out of memory","cuda error: out of memory","resource temporarily unavailable",
          "cuda-capable device is busy","cuda-capable devices are busy")):
            stamp(LOG/"last_failure.json",dict(at=datetime.now().astimezone().isoformat(),stage=text,
                                              rc=result.returncode))
            raise subprocess.CalledProcessError(result.returncode,cmd)
        time.sleep(60)


def evaluate(route, mode, cohort=None):
    out = ROOT/route/"evaluations" if cohort is None else ROOT/cohort/route
    weights = (ROOT.parent if route=="C_v4" else ROOT)/route/"checkpoints/step-00200000.pt"
    args = [] if cohort is None else ["--map-manifest", (CV5 if cohort=="independent" else ROOT)/"configs"/f"{cohort}_validation.json"]
    run("evaluate.py","--route",route,"--checkpoint",weights,"--step",200000,
        "--mode",mode,"--output",out,*args)


def main():
    if (LOG/"complete.json").is_file():
        return
    if not (ROOT/"reports/reward_validation.json").is_file():
        run("validate_rewards.py")
    if not (ROOT/"reports/model_validation.json").is_file():
        run("validate_model.py")
    for route in ROUTES:
        done = ROOT/route/"logs/complete.json"
        if not done.exists():
            run("train.py","--route",route)
        if not done.exists():
            print("Trainer stopped with resumable checkpoint",flush=True)
            return
        results=json.loads(done.read_text())
        assert (results["gradient_updates"],results["total_world_steps"]) == (200000,210000)
        for step in (50000,100000,150000,200000):
            assert (ROOT/route/"evaluations"/str(step)/"default_actor.json").exists()
    for route in ROUTES:
        for mode in ("target_default","target_efficiency","target_conservative","target_reward_mppi","target_safe_mppi"):
            evaluate(route,mode)
    for route in ROUTES:
        evaluate(route,"default_actor","independent")
    # The archived C_v4 rollout lacks per-frame speed, acceleration and controls.
    # One matched track pass supplements only these diagnostics, never the historical outcomes.
    run("evaluate.py","--route","C_v4","--step",200000,"--checkpoint",ROOT.parent/"C_v4/checkpoints/step-00200000.pt",
        "--mode","default_actor","--output",ROOT/"matched_cv4/C_v4")
    if not (ROOT/"configs/fresh_validation.json").is_file():
        run("fresh_validation.py")
    if json.loads((ROOT/"configs/fresh_validation.json").read_text())["available"]:
        for route in (*ROUTES,"C_v4"):
            evaluate(route,"default_actor","fresh")
        evaluate("C_v4","all_ppo","fresh")
    run("frame_diagnostics.py")
    run("telemetry.py")
    run("postprocess.py")
    assert (ROOT/"REPORT_CV6.md").stat().st_size > 0
    stamp(LOG/"complete.json",dict(finished=datetime.now().astimezone().isoformat(),
                                    total_formal_updates=400000,warmup_world_steps=20000))
    (LOG/"current_stage").write_text("complete\n")
    print("C_v6 complete",flush=True)


if __name__=="__main__":
    LOG.mkdir(exist_ok=True)
    with (LOG/"pipeline.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
