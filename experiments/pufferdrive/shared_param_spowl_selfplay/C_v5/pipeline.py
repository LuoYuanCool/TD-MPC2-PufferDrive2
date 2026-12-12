"""Run the user-requested GPU phases serially. Completed stages are safe to revisit."""
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from tempfile import TemporaryFile

ROOT=Path(__file__).resolve().parent
PYTHON=sys.executable
CV4=ROOT.parent/"C_v4/checkpoints/step-00200000.pt"
log=ROOT/"logs"
env=dict(os.environ,PYTHONDONTWRITEBYTECODE="1",MPLBACKEND="Agg",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")

def run(*args):
    message=" ".join(str(a) for a in args)
    print(datetime.now().astimezone().isoformat(),message,flush=True)
    tmp=log/"current_stage.tmp"
    tmp.write_text(message+"\n");tmp.replace(log/"current_stage")
    command=[PYTHON,"-B","-u",*map(str,args)]
    # Captured stderr supplies the error class on recovery without re-running healthy jobs.
    # stdout continues to stream to the systemd log.
    for attempt in range(3):
        with TemporaryFile(mode="w+",dir=log) as err:
            result=subprocess.run(command,cwd=ROOT,env=env,stderr=err)
            err.seek(0)
            details=err.read()
            if details: print(details,file=sys.stderr,flush=True)
        if result.returncode==0:break
        transient=any(s in details.lower() for s in ("cuda out of memory","cuda error: out of memory","resource temporarily unavailable","cuda-capable device is busy","cuda-capable devices are busy"))
        if not transient or attempt==2:break
        print(f"Transient resource failure; retry {attempt+1}/2 from the last complete checkpoint.",flush=True)
        time.sleep(60)
    if result.returncode:
        record={"failed_stage":message,"returncode":result.returncode,"time":datetime.now().astimezone().isoformat()}
        (log/"failed_stage.json").write_text(json.dumps(record,indent=2)+"\n")
        raise subprocess.CalledProcessError(result.returncode,args)
    failure=log/"failed_stage.json"
    if failure.exists() and json.loads(failure.read_text())["failed_stage"]==message:
        failure.rename(log/"last_recovered_failure.json")

def evaluate(weights,step,mode,destination,manifest=None):
    opts=[] if manifest is None else ["--map-manifest",manifest]
    run("evaluate.py","--checkpoint",weights,"--step",step,"--mode",mode,"--output",destination,*opts)

def main():
    if (log/"complete.json").exists():return
    # Historical GPU jobs are performed first; this entry point also works after a reboot.
    if not (ROOT/"baseline/evaluations/200000/milestone_done.json").is_file():
        subprocess.run(["bash","baseline_eval.sh"],cwd=ROOT,env=env,check=True)
    run("cv5_report.py","baseline")
    if not (ROOT/"analysis/cv4/paired_case_validation.csv").is_file():
        # Individual trace equivalence is checked in the case script; population
        # training proceeds even if one optional representative trace cannot align.
        try:
            run("replay_cv4_cases.py","--device","cuda")
        except subprocess.CalledProcessError as exc:
            (log/"paired_case_error.txt").write_text(f"Historical case replay exited {exc.returncode}. See run.log.\n")

    for branch,nodes in [("prefix",(50000,100000)),("B",(150000,200000,250000,300000)),
                          ("A",(150000,200000,250000,300000)),("C",(50000,100000,150000,200000,250000,300000))]:
        run("train.py","--branch",branch)
        completion=ROOT/branch/"logs/complete.json"
        if not completion.exists():
            print("Trainer safely stopped before the branch endpoint",flush=True)
            return
        if json.loads(completion.read_text())["gradient_updates"]!=nodes[-1]:raise ValueError(completion)
        for step in nodes:
            evaluate(ROOT/branch/"checkpoints"/f"step-{step:08d}.pt",step,"default_actor",ROOT/branch/"evaluations")
    run("cv5_report.py","select")
    best=json.loads((ROOT/"reports/best_actor.json").read_text())
    weights,step=best["checkpoint"],best["step"]
    for mode in ("target_default","target_efficiency","target_conservative","target_reward_mppi","target_ppo","target_safe_mppi"):
        evaluate(weights,step,mode,ROOT/"best/evaluations")
    independent=ROOT/"configs/independent_validation.json"
    if json.loads(independent.read_text())["available"]:
        evaluate(weights,step,"default_actor",ROOT/"independent/best",independent)
        for mode in ("default_actor","all_ppo"):
            evaluate(CV4,200000,mode,ROOT/"independent/C_v4",independent)
    run("cv5_report.py","final")
    stamp=log/"complete.json.tmp"
    stamp.write_text(json.dumps(dict(time=datetime.now().astimezone().isoformat(),formal_updates=800000,
                                     best_branch=best["branch"],best_step=step))+"\n")
    stamp.replace(log/"complete.json")
    print("C_v5 complete",flush=True)
if __name__=="__main__":
    with (log/"pipeline.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
