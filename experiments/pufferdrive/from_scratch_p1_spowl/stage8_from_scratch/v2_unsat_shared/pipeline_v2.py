"""Run authorized diagnostics/preflight before sequential single-GPU training."""
from datetime import datetime
import json
from pathlib import Path
import signal
import subprocess
import sys
from zoneinfo import ZoneInfo

from common_v2 import ROOT,SHARED,PREFLIGHT,CONFIG,DIRS,REPORTS,write_json
from learner_v2 import cut_config

STATUS=SHARED/"pipeline_status.json"
active=None
stop=False
ISOLATION_REVISION=1


def status(label,**fields):
    p=dict(status=label,time=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
           isolation_revision=ISOLATION_REVISION,**fields)
    write_json(STATUS,p)
    print(json.dumps(p,ensure_ascii=False),flush=True)


def sigterm(*_):
    global stop
    stop=True
    if active is not None and active.poll() is None:
        active.terminate()


def run(file,*args):
    global active
    if stop:raise SystemExit(75)
    active=subprocess.Popen([sys.executable,"-u","-X","faulthandler",str(SHARED/file),*map(str,args)],cwd=ROOT)
    code=active.wait()
    active=None
    if stop or code==75:raise SystemExit(75)
    if code!=0:raise RuntimeError(f"{file} {args!r} returned {code}")


def main():
    if STATUS.exists():
        prior=json.loads(STATUS.read_text())
        if prior["status"]=="COMPLETE":
            return
        if prior["status"]=="STOPPED":
            recovering=(prior.get("isolation_revision") is None and
                        prior.get("error")=="RuntimeError(\"train_v2.py ('C', '--cap', 200000) returned -11\")")
            if not recovering:
                return
    audit=json.loads((SHARED/"checkpoint_100k_audit.json").read_text())
    smoke=json.loads((SHARED/"subprocess_eval_smoke.json").read_text())
    assert audit["strict_resume_pass"] and audit["step"]==100000 and audit["updates"]==99000
    assert (smoke["status"]=="PASS" and smoke["child_exit_code"]==0
            and smoke["after_eval_updates"]>=1000 and smoke["native_library_unchanged"])
    assert CONFIG.exists()
    assert (REPORTS/"REPORT_READONLY_500K_CRITIC_AND_TTC.md").exists()
    assert json.loads(PREFLIGHT.read_text())["status"]=="PASS"
    c_dir=ROOT/DIRS["C"]
    output=c_dir/"evaluations/00100000/p1_reward_mppi"
    if not (output/"summary.json").exists():
        status("EVALUATING",arm="C",step=100000,mode="p1_reward_mppi")
        run("evaluate_v2.py","--checkpoint",c_dir/"checkpoints/step-00100000.pt",
            "--mode","p1_reward_mppi","--output",output)
        assert (output/"summary.json").is_file()
    for arm in ("C","B"):
        cap=200000 if arm=="C" else json.loads((SHARED/"C_150K_promotion.json").read_text())["expected_terminal"]
        done=ROOT/DIRS[arm]/"logs/complete.json"
        if not done.exists():
            if arm=="B" and not (SHARED/"B_start_parity.json").is_file():
                status("VERIFYING_INITIAL_PARITY",arm=arm)
                run("verify_b_start.py")
            status("TRAINING",arm=arm,cap=cap,configuration=cut_config())
            run("train_v2.py",arm,"--cap",cap)
        result=json.loads(done.read_text())
        assert result["step"] in (150000,200000) and result["v2_settings"]==cut_config()
    c,b=(json.loads((ROOT/DIRS[arm]/"logs/complete.json").read_text()) for arm in ("C","B"))
    assert c["step"]==b["step"]
    status("REPORTING",step=c["step"])
    run("report_v2.py",c["step"])
    status("COMPLETE",step=c["step"],paired_run_complete=True)


if __name__=="__main__":
    signal.signal(signal.SIGTERM,sigterm)
    signal.signal(signal.SIGINT,sigterm)
    try:
        main()
    except (RuntimeError,AssertionError,FileNotFoundError) as exc:
        status("STOPPED",paired_run_complete=False,error=repr(exc))
        sys.exit(78)
