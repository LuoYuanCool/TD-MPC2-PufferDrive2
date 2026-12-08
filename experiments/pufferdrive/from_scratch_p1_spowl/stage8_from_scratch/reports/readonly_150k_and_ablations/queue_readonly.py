"""Restartable, sequential, subprocess-isolated evaluation queue."""
import subprocess
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

from shared import OUT, ROOT, STEPS, BASE, SAFE, read, write_json


def time_now():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")


def jobs():
    # The common reference rollout is already C 150K Actor-only.
    for a in "BC":
        for m in BASE:
            if (a,m)!=("C","actor_only"):
                yield a,150000,m,None
    for m in BASE[1:]:
        yield "C",100000,m,None
    for s in STEPS:
        for m in SAFE:
            yield "C",s,m,None
    # BB is mathematically identical to the historical reward planner.
    # Re-evaluate CC with B's frozen terminal Actor to retain a factorial.
    for s in STEPS:
        for prior,value in ("BC","CB","CC"):
            yield value,s,BASE[1],prior


def main():
    tasks = list(jobs())
    assert read(OUT/"engineering_preflight.json")["status"]=="PASS"
    assert read(OUT/"offline/calibration.json")["scenes"]==256
    for a in "BC":
        assert read(OUT/"offline"/f"gradients_{a}.json")["batches"]==16
    for i,(arm,step,mode,prior) in enumerate(tasks,1):
        item = dict(index=i, total=len(tasks), arm=arm, step=step, mode=mode, prior=prior)
        write_json(OUT/"queue_status.json",dict(status="EVALUATING",time=time_now(),**item))
        print(item,flush=True)
        command = [sys.executable,"-u","-X","faulthandler",str(OUT/"evaluate_readonly.py"),
                   arm,str(step),mode]
        if prior:
            command += ["--prior",prior]
        try:
            subprocess.run(command,check=True,cwd=ROOT)
        except subprocess.CalledProcessError as exc:
            write_json(OUT/"queue_status.json",dict(status="FAILED",time=time_now(),exit_code=exc.returncode,**item))
            raise
    write_json(OUT/"queue_status.json",dict(status="REPORTING",time=time_now(),total=len(tasks)))
    subprocess.run([sys.executable,"-u",str(OUT/"report.py")],check=True,cwd=ROOT)
    write_json(OUT/"queue_status.json",dict(status="COMPLETE",time=time_now(),total=len(tasks),updates=0))


if __name__=="__main__":
    main()
