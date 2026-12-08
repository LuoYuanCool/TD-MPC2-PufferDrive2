"""One process owns a training arm and its committed native state."""
import argparse
from datetime import datetime
from zoneinfo import ZoneInfo
import json
import os
import signal
from time import monotonic

from runtime import (ARMS, HERE, INIT, MILESTONES, PROTOCOL, LifecycleCollector,
                     Planner, Replay, Rollout, checkpoint_state, configure_device,
                     exploration, load_full, load_initial, make, make_env, record, save, write_json)
import numpy as np
import torch


def write_model(path,agent,layout,step,updates):
    save(path,dict(model=agent.model.state_dict(),native_layout=layout,step=step,updates=updates,
                   arm=agent.arm,protocol=PROTOCOL))


def summarize_window(keys,buffer,step,seconds):
    m=np.concatenate(buffer)
    stats=dict(zip(keys,m.mean(0).tolist()))
    gradient={}
    for key,label in (("pi_grad_norm","actor"),("grad_norm","critic")):
        col=m[:,keys.index(key)]
        p50,p95=np.percentile(col,[50,95])
        gradient[label]=dict(p50=float(p50),p95=float(p95),p95_over_h=float(p95/5),
                             max=float(col.max()),fraction_clipped=float((col>20).mean()))
    return dict(type="training_10k",step=step,n=int(len(m)),sps=len(m)/seconds,seconds=seconds,
                nonfinite=int((~np.isfinite(m)).sum()),means=stats,gradients=gradient)


def diverging(recent):
    if len(recent)<3 or not all(
        max(x["gradients"][k]["fraction_clipped"] for k in ("actor","critic"))>.95 for x in recent
    ):
        return False
    # Both a persistent high clip rate and a rising nonconvergent loss are required.
    losses=[max(abs(x["means"][k]) for k in ("total_loss","pi_loss")) for x in recent]
    return bool(losses[1]>2*max(losses[0],1e-12) and losses[2]>2*losses[1])


def train(arm, stop, log_root, *, fresh_exploration=False):
    preflight=json.loads((HERE/"reports/engineering_preflight.json").read_text())
    if preflight["status"]!="PASS":
        raise RuntimeError("Engineering preflight must pass before the first formal update")
    configure_device()
    agent,layout=make(arm)
    env=make_env(agent.cfg)
    replay=Replay(agent.cfg)
    collector=LifecycleCollector(env)
    planner=Planner(agent,env.size)
    root=log_root/ARMS[arm]
    for sub in ("checkpoints","logs","evaluations"):
        (root/sub).mkdir(parents=True,exist_ok=True)
    resume=root/"checkpoints/resume.pt"
    committed_from=resume if resume.exists() else None
    initial=INIT
    if committed_from is None:
        if fresh_exploration:
            if arm!="C":
                raise ValueError("The C-only exploration entry applies to arm C")
            initial=root/"checkpoints/seed_exploration.pt"
        exploration(output=initial)
        if fresh_exploration and INIT.is_file():
            seed_data=torch.load(initial,map_location="cpu",weights_only=False,mmap=True)
            common_data=torch.load(INIT,map_location="cpu",weights_only=False,mmap=True)
            a,b=seed_data["buffer"],common_data["buffer"]
            assert seed_data["step"]==common_data["step"]==1000
            assert a["episode_boundaries"]==b["episode_boundaries"]
            assert a["buffer"]["_writer"]==b["buffer"]["_writer"]
            actual=a["buffer"]["_storage"]["_storage"]
            reference=b["buffer"]["_storage"]["_storage"]
            assert actual.keys()==reference.keys()
            for name in actual:
                torch.testing.assert_close(actual[name],reference[name],rtol=0,atol=0,equal_nan=True)
            write_json(root/"logs/initial_replay_parity.json",dict(env_steps=1000,optimizer_updates=0,
                       replay_rows=a["total_replay_rows"],episodes=a["episodes"],identical_to_common=True,
                       native_collection_from_empty=True))
            print("C fresh 1,000-step Replay matches archived common exploration",flush=True)
    stop_after=[False]
    def request(*_):
        stop_after[0]=True
    for sig in (signal.SIGTERM,signal.SIGINT):
        signal.signal(sig,request)
    try:
        with (root/"logs/episodes.jsonl").open("a+",buffering=1) as episodes, (root/"logs/telemetry.jsonl").open("a+",buffering=1) as logs, (root/"logs/live_progress.jsonl").open("a",buffering=1) as live_file:
            files={"episodes":episodes,"telemetry":logs}
            wall=0.
            window_prior=0.
            recent,window=[],[]
            if committed_from is not None:
                state=load_full(committed_from,agent,env,collector,replay,planner)
                step,updates=state["step"],state["updates"]
                wall=state["training_seconds"]
                recent=state["last_windows"]
                # An operator-triggered save at a nonperiodic point may include
                # the partial monitoring window. Continue using the same samples.
                window=state.get("partial_metrics",[])
                window_prior=state.get("partial_window_seconds",0.)
                for tag,file in files.items():
                    if file.tell()<state["offsets"][tag]:
                        raise RuntimeError(f"Truncated committed {tag} output")
                    file.truncate(state["offsets"][tag])
                    file.seek(0,2)
                del state
            else:
                step,text=load_initial(agent,env,collector,replay,planner,initial)
                updates=0
                for file in files.values():
                    if file.tell():
                        file.truncate(0)
                episodes.write(text)
            assert updates==step-agent.cfg.seed_steps
            if step>stop:
                raise RuntimeError("Requested milestone predates current authoritative resume")
            if step==stop:
                p=root/"checkpoints"/f"step-{step:08d}.pt"
                if not p.exists():
                    write_model(p,agent,layout,step,updates)
                final=root/"checkpoints/final.pt"
                if step==1_000_000 and not final.exists():
                    write_model(final,agent,layout,step,updates)
                timing=root/"logs"/f"at-{step:08d}.json"
                if not timing.exists():
                    write_json(timing,dict(step=step,updates=updates,training_seconds=wall,
                               arm=arm,gpu=torch.cuda.get_device_name(),recovered_from_checkpoint=True))
                return
            print(f"ARM {arm} | {step:,} -> {stop:,} | existing updates={updates:,} | H=5",flush=True)
            runner=Rollout(agent,env,collector,replay,planner)
            last_beat=window_started=start=monotonic()
            meter_step,meter_time=step,start
            def live(now):
                nonlocal meter_step,meter_time
                duration=now-meter_time
                row=dict(arm=arm,step=step,updates=updates,target=stop,status="training",
                         wall_time=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
                         interval_steps=step-meter_step,interval_seconds=duration,sps=(step-meter_step)/duration)
                write_json(root/"logs/live_progress.json",row)
                record(live_file,row)
                meter_step,meter_time=step,now
            def commit():
                for file in files.values():
                    file.flush()
                    os.fsync(file.fileno())
                state=checkpoint_state(agent,env,collector,replay,planner,step=step,updates=updates)
                state.update(offsets={k:f.tell() for k,f in files.items()},last_windows=recent,
                             partial_metrics=window,partial_window_seconds=window_prior+monotonic()-window_started,
                             training_seconds=wall+monotonic()-start)
                save(resume,state,previous=True)
            try:
                while step<stop:
                    boundary=min(stop,(step//5000+1)*5000)
                    count=min(env.size,boundary-step)
                    block=runner.run_tick(step,count,episodes)
                    window.append(block)
                    step+=count
                    updates+=count
                    now=monotonic()
                    if now-meter_time>=30 or step==stop:
                        live(now)
                    if now-last_beat>=600:
                        print(f"HEARTBEAT {arm} step {step:,} / {stop:,}, {updates:,} updates",flush=True)
                        last_beat=now
                    if step%10_000==0:
                        row=summarize_window(runner.keys,window,step,window_prior+now-window_started)
                        record(logs,row)
                        window=[]
                        window_started=monotonic()
                        window_prior=0.
                        recent=(recent+[row])[-3:]
                        print(f"{arm} {step:,}/{stop:,} {row['sps']:.2f} SPS actor={row['means']['pi_loss']:.6f} critic={row['means']['total_loss']:.6f}",flush=True)
                        if diverging(recent):
                            raise FloatingPointError("Loss diverged with persistent clipping above 95%")
                    if step%25_000==0:
                        from telemetry import sample_diagnostics
                        sample_diagnostics(agent,replay,step,logs)
                    if step%50_000==0 or step==stop or stop_after[0]:
                        commit()
                    if step in MILESTONES:
                        write_model(root/"checkpoints"/f"step-{step:08d}.pt",agent,layout,step,updates)
                        if step==1_000_000:
                            write_model(root/"checkpoints/final.pt",agent,layout,step,updates)
                    if stop_after[0]:
                        raise SystemExit(75)
                write_json(root/"logs"/f"at-{step:08d}.json",
                           dict(step=step,updates=updates,training_seconds=wall+monotonic()-start,
                                elapsed_seconds_segment=monotonic()-start,arm=arm,gpu=torch.cuda.get_device_name()))
            except torch.cuda.OutOfMemoryError as exc:
                write_json(root/"logs/retryable_fault.json",dict(arm=arm,last_finished_step=step,
                           error_type=type(exc).__name__,error=str(exc),resume=str(resume)))
                print(f"GPU memory unavailable at {step:,}; supervisor will reopen the last commit",flush=True)
                raise SystemExit(75) from exc
            except (FloatingPointError,RuntimeError,ValueError) as exc:
                write_json(root/"logs/hard_fault.json",dict(arm=arm,last_finished_step=step,
                           error_type=type(exc).__name__,error=str(exc),resume=str(resume)))
                raise
    finally:
        env.close()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("arm",choices=tuple(ARMS))
    p.add_argument("stop",type=int,choices=MILESTONES)
    p.add_argument("--fresh-exploration",action="store_true")
    a=p.parse_args()
    train(a.arm,a.stop,HERE,fresh_exploration=a.fresh_exploration)
