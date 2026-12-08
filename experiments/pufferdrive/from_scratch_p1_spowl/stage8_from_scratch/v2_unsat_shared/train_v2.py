"""Single-process native learner with atomic milestones and frozen promotion rules."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from time import perf_counter
from zoneinfo import ZoneInfo

import numpy as np
import torch

from common_v2 import (ROOT,SHARED, DIRS, OLD, PREFLIGHT, INITIAL, PROTOCOL, AT, Replay,
                      make_env,Planner,LifecycleCollector,Rollout,configure_device,save,write_json)
from learner_v2 import make_v2,cut_config,samples,check_bounds
from runtime import actor_weight,load_initial,load_full,checkpoint_state,record
from train_stage8 import diverging,summarize_window


EVAL_MODES = ("actor_only", "p1_reward_mppi", "p1_safe_mppi")
PROMOTION_NODES = (100000,110000,120000,125000,130000,140000,150000)


class HardStop(RuntimeError):
    """An explicitly authorized numerical or native-trajectory safety stop."""


def read(path):return json.loads(path.read_text())


def C_gate(phases,root,recent):
    a=read(root/"evaluations/00100000/actor_only/summary.json")
    old=read(OLD/"evaluations/00100000/actor_only/summary.json")
    score=a["outside"]["route_completion"]
    old_score=old["outside"]["route_completion"]
    at150=phases[150000]
    zero=at150["trajectory_actual_sampling"]["jacobian"]["all"]["exact_zero"]
    a0=phases[100000]["mean"]["cos_win_local_temporal"]
    a1=at150["mean"]["cos_win_local_temporal"]
    cosine_history={step:phases[step]["mean"]["cos_win_local_temporal"] for step in PROMOTION_NODES}
    ratios=at150["mean"]["rho_presat_total"]
    persistent_clip=len(recent)>=3 and any(all(r["gradients"][mode]["fraction_clipped"]>.95 for r in recent)
                                          for mode in ("actor","critic"))
    checks=dict(no_nonfinite=all(r["nonfinite"]==0 for r in recent),no_persistent_clipping=not persistent_clip,
                exact_zero_under_half_percent=zero<.005,fifth_channel_not_dominant=ratios<.80,
                cosine_at_100k=a0 is not None and a0>-.05,
                cosine_at_150k=a1 is not None and a1>-.05,
                all_review_cosines=all(x is not None and x>-.05 for x in cosine_history.values()),
                improved_100k_actor_route_on_outside_scenes=score>old_score)
    return dict(allow_200k=all(checks.values()),checks=checks,expected_terminal=200000 if all(checks.values()) else 150000,
                zero_jacobian=zero,rho_presat_total=ratios,cosine_100k=a0,cosine_150k=a1,cosine_history=cosine_history,
                route_100k=score,old_route_100k=old_score)


def evaluate(arm,step,modes=EVAL_MODES):
    directory=ROOT/DIRS[arm]
    checkpoint=directory/"checkpoints"/f"step-{step:08d}.pt"
    for mode in modes:
        output=directory/"evaluations"/f"{step:08d}"/mode
        if (output/"summary.json").exists():
            continue
        command=[sys.executable,"-u","-X","faulthandler",str(SHARED/"evaluate_v2.py"),
                 "--checkpoint",str(checkpoint),"--mode",mode,"--output",str(output)]
        print(f"Starting isolated evaluator for {arm} {step:,} {mode}",flush=True)
        subprocess.run(command,check=True,cwd=ROOT)
        assert (output/"summary.json").is_file()
        print(f"Isolated evaluator exited 0 for {arm} {step:,} {mode}",flush=True)


def train(arm,cap):
    assert read(PREFLIGHT)["status"]=="PASS"
    configure_device()
    agent,layout=make_v2(arm)
    env=make_env(agent.cfg)
    replay=Replay(agent.cfg)
    collector=LifecycleCollector(env)
    planner=Planner(agent,env.size)
    frozen=cut_config()
    r=ROOT/DIRS[arm]
    for child in ["checkpoints","logs","evaluations"]:
        (r/child).mkdir(parents=True,exist_ok=True)
    resume=r/"checkpoints"/("resume-post-100k.pt" if arm=="C" else "resume.pt")
    source=resume
    if arm=="C" and not source.exists():
        source=r/"checkpoints/resume-00100000.pt"
        assert source.is_file()
    control=dict(stop=False)
    def pause(*_):
        control["stop"]=True
    for sig in (signal.SIGINT,signal.SIGTERM):signal.signal(sig,pause)
    try:
        with (r/"logs/episodes.jsonl").open("a+",buffering=1) as ep, (r/"logs/telemetry.jsonl").open("a+",buffering=1) as log:
            files={"episodes":ep,"telemetry":log}
            start=perf_counter(); wall=0.; recent=[]; window=[]; previous_seconds=0.
            phases={}
            if source.exists():
                s=load_full(source,agent,env,collector,replay,planner)
                assert s["v2_settings"]==frozen and s["cap"]==cap
                for k,f in files.items():
                    assert f.tell()>=s["log_offsets"][k]
                    if f.tell()!=s["log_offsets"][k]:
                        f.truncate(s["log_offsets"][k])
                        f.seek(0,2)
                step=s["step"]; updates=s["updates"]
                agent.terminal_weight.fill_(actor_weight(step))
                recent=s["windows"];window=s.get("partial_metrics",[]);wall=s["seconds"]
                previous_seconds=s.get("partial_seconds",0.)
                phases={int(k):v for k,v in s["phase_data"].items()}
                del s
            else:
                for f in files.values():f.truncate(0)
                step,seed_entries=load_initial(agent,env,collector,replay,planner,INITIAL)
                updates=0
                ep.write(seed_entries)
            assert planner.model is agent.model
            check_bounds(agent.model); check_bounds(planner.model)
            assert updates==step-1000
            roll=Rollout(agent,env,collector,replay,planner)
            last=window_start=meter=perf_counter()
            base=step
            end=cap
            print(f"V2 {arm} | step {step:,}, cap {cap:,}, lambda_sat={agent.sat_coefficient}",flush=True)
            if not source.exists():
                record(log,samples(agent,replay,step,deep=False)|{"initial_only":True})

            def commit(node=False):
                check_bounds(agent.model)
                for f in files.values():
                    f.flush();os.fsync(f.fileno())
                s=checkpoint_state(agent,env,collector,replay,planner,step=step,updates=updates)
                s.update(v2_settings=frozen,cap=cap,windows=recent,partial_metrics=window,
                         partial_seconds=previous_seconds+perf_counter()-window_start,
                         phase_data=phases,seconds=wall+perf_counter()-start,
                         log_offsets={k:f.tell() for k,f in files.items()})
                save(resume,s,previous=arm=="B")
                if node:
                    full=r/"checkpoints"/f"resume-{step:08d}.pt"
                    if not full.exists():
                        os.link(resume,full)
                    lite=r/"checkpoints"/f"step-{step:08d}.pt"
                    if not lite.exists():
                        save(lite,dict(model=agent.model.state_dict(),protocol=PROTOCOL,step=step,updates=updates,
                                       arm=arm,native_layout=layout,v2_settings=frozen))

            def done_node():
                if step in (100000,200000):
                    torch.cuda.synchronize()
                    try:
                        evaluate(arm,step)
                    except subprocess.CalledProcessError:
                        if control["stop"]:
                            raise SystemExit(75)
                        raise
                    if control["stop"]:
                        raise SystemExit(75)
                if step==100000 and arm=="B":
                    subprocess.run([sys.executable,"-u",str(SHARED/"report_v2.py"),"100000"],check=True,cwd=ROOT)
                if arm=="C" and step==150000:
                    verdict=C_gate(phases,r,recent)
                    write_json(SHARED/"C_150K_promotion.json",verdict)
                    print("C 150K promotion",verdict,flush=True)
                    return verdict["expected_terminal"]
                return end

            if step in AT:
                # The immutable checkpoint and the evaluator outputs survive
                # an interruption independently.
                for stem in ("resume","step"):
                    assert (r/"checkpoints"/f"{stem}-{step:08d}.pt").is_file()
                end=done_node()
            while step<end:
                boundary=min(end,(step//5000+1)*5000)
                count=min(env.size,boundary-step)
                try:
                    block=roll.run_tick(step,count,ep)
                except FloatingPointError as exc:
                    raise HardStop(str(exc)) from exc
                window.append(block)
                step+=count;updates+=count
                now=perf_counter()
                if now-meter>=30:
                    row=dict(arm=arm,step=step,updates=updates,target=end,
                             time=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
                             sps=(step-base)/(now-meter),status="training")
                    write_json(r/"logs/live_progress.json",row)
                    record(log,dict(type="heartbeat",**row))
                    meter=now;base=step
                if step%10000==0:
                    gauge=summarize_window(roll.keys,window,step,previous_seconds+now-window_start)
                    record(log,gauge)
                    recent=(recent+[gauge])[-3:]
                    window=[];window_start=perf_counter();previous_seconds=0.
                    print(f"{arm} {step:,} {gauge['sps']:.3f} SPS",flush=True)
                    if diverging(recent):
                        commit(node=step in AT)
                        raise HardStop("persistent clips above 95% and diverging loss")
                if step%25000==0 or step%10000==0:
                    deep=step in (50000,150000)
                    telemetry=samples(agent,replay,step,deep=deep)
                    record(log,telemetry)
                    if step in AT or arm=="C" and step in PROMOTION_NODES:
                        phases[step]=telemetry
                if step in AT:
                    commit(node=True)
                    if step==50000 and phases[step]["trajectory_actual_sampling"]["jacobian"]["all"]["exact_zero"]>=.005:
                        raise HardStop("50K exact tanh derivative zero rate at or above 0.5%")
                    end=done_node()
                if control["stop"]:
                    if step not in AT:commit()
                    raise SystemExit(75)
            assert step==end and end<=200000
            write_json(r/"logs/complete.json",dict(arm=arm,step=step,updates=updates,
                      training_and_evaluation_seconds=wall+perf_counter()-start,v2_settings=frozen))
    except (HardStop,FloatingPointError,RuntimeError,AssertionError,subprocess.CalledProcessError) as e:
        write_json(r/"logs/fault.json",dict(arm=arm,error=repr(e),step=locals().get("step"),resume=str(resume),
                                           status="HARD_STOP" if isinstance(e,HardStop) else "ERROR"))
        raise
    finally:
        env.close()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("arm",choices=("C","B"))
    p.add_argument("--cap",type=int,choices=(150000,200000),default=200000)
    a=p.parse_args()
    train(a.arm,a.cap)
