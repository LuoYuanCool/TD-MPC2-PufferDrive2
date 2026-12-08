"""Supervise sequential single-GPU training and isolated milestone evaluations."""
import argparse
from datetime import datetime
from zoneinfo import ZoneInfo
import json
from pathlib import Path
import signal
import shutil
import subprocess
import sys

from runtime import ARMS, HERE, MILESTONES, PROTOCOL, write_json


REPORTS=HERE/"reports"
STATUS=REPORTS/"pipeline_status.json"
child=None
stopping=False


def mark(event, **state):
    row=dict(status=event,time=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),**state)
    write_json(STATUS,row)
    print(json.dumps(row,ensure_ascii=False),flush=True)


def on_stop(sig,_):
    global stopping
    stopping=True
    if child is not None:
        child.send_signal(signal.SIGTERM)


def command(file,*args):
    global child
    if stopping:
        raise SystemExit(75)
    child=subprocess.Popen([sys.executable,"-u",str(HERE/file),*map(str,args)],cwd=HERE)
    code=child.wait()
    child=None
    if stopping or code==75:
        raise SystemExit(75)
    if code:
        raise RuntimeError(f"{file} {args!r} exited {code}")


def run_c_only():
    if shutil.disk_usage(HERE).free < 15*10**9:
        raise RuntimeError("Insufficient disk space for C's two rolling Replay snapshots and evaluation results")
    prior=json.loads(STATUS.read_text()) if STATUS.exists() else {}
    if prior.get("status") in ("COMPLETE","HARD_FAULT"):
        return
    p=REPORTS/"engineering_preflight.json"
    if not p.is_file() or json.loads(p.read_text())["status"]!="PASS":
        raise RuntimeError("Engineering preflight has not passed")
    from evaluate_stage8 import frozen_cohort
    frozen_cohort()
    root=HERE/ARMS["C"]
    for point in MILESTONES:
        ck=root/"checkpoints"/f"step-{point:08d}.pt"
        timing=root/"logs"/f"at-{point:08d}.json"
        if not ck.is_file() or not timing.is_file():
            mark("TRAINING",arm="C",milestone=point,horizon=5,seed=1,key="111")
            command("train_stage8.py","C",point,"--fresh-exploration")
            assert ck.is_file()
        for mode in ("actor_only","p1_safe_mppi"):
            dest=root/"evaluations"/f"{point:08d}"/mode/"summary.json"
            if not dest.is_file():
                mark("EVALUATING",arm="C",milestone=point,mode=mode)
                command("evaluate_stage8.py","C",point,mode)
                assert dest.is_file()
        if point>=200_000:
            label={200000:"200K",500000:"500K",1000000:"1M"}[point]
            report=REPORTS/f"REPORT_STAGE8_C_ONLY_{label}.md"
            if not report.is_file():
                mark("REPORTING",arm="C",milestone=point)
                command("stage8_c_report.py",point)
                assert report.is_file()
        else:
            mark("MILESTONE_COMPLETE",arm="C",milestone=point)
    mark("COMPLETE",arms=["C"],milestone=MILESTONES[-1])

def run():
    if shutil.disk_usage(HERE).free < 45*10**9:
        raise RuntimeError("Insufficient disk space for six final and previous Replay snapshots plus atomic write")
    p=REPORTS/"engineering_preflight.json"
    if not p.is_file() or json.loads(p.read_text())["status"]!="PASS":
        raise RuntimeError("Engineering preflight has not passed")
    from evaluate_stage8 import frozen_cohort
    frozen_cohort()
    for target in PROTOCOL["round_end"]:
        milestones=[m for m in MILESTONES if m<=target and m>({200000:0,500000:200000,1000000:500000}[target])]
        for arm,dirname in ARMS.items():
            root=HERE/dirname
            for point in milestones:
                ck=root/"checkpoints"/f"step-{point:08d}.pt"
                if not ck.is_file():
                    mark("TRAINING",arm=arm,milestone=point,round_end=target)
                    command("train_stage8.py",arm,point)
                    assert ck.is_file()
                modes=("actor_only","p1_safe_mppi","implicit_h3") if arm=="A" else ("actor_only","p1_safe_mppi")
                for mode in modes:
                    dest=root/"evaluations"/f"{point:08d}"/mode/"summary.json"
                    if not dest.is_file():
                        mark("EVALUATING",arm=arm,milestone=point,mode=mode,round_end=target)
                        command("evaluate_stage8.py",arm,point,mode)
                        assert dest.is_file()
        mark("REPORTING",round_end=target)
        command("stage8_report.py",target)
    mark("COMPLETE",round_end=PROTOCOL["round_end"][-1],arms=list(ARMS))


if __name__=="__main__":
    signal.signal(signal.SIGTERM,on_stop)
    signal.signal(signal.SIGINT,on_stop)
    parser=argparse.ArgumentParser()
    parser.add_argument("--c-only",action="store_true")
    args=parser.parse_args()
    if args.c_only:
        STATUS=REPORTS/"pipeline_status_c_only.json"
    try:
        run_c_only() if args.c_only else run()
    except (RuntimeError,AssertionError) as exc:
        last=json.loads(STATUS.read_text()) if STATUS.exists() else None
        mark("HARD_FAULT",error=f"{type(exc).__name__}: {exc}",last=last)
        sys.exit(78)
