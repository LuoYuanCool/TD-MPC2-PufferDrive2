"""64 + 64 exact execution replay and measured collector/update throughput."""
import gc
from io import StringIO
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from runtime import (HERE, Planner, Replay, Rollout, LifecycleCollector, checkpoint_state,
                     configure_device, exploration, load_full, load_initial, make, make_env,
                     save, write_json)
from engineering05 import max_diff


def short_run(path, arm, *, resume=None, to_save=None, count=64):
    agent,_=make(arm,capacity=4096)
    env=make_env(agent.cfg)
    collector=LifecycleCollector(env)
    replay=Replay(agent.cfg)
    planner=Planner(agent,env.size)
    try:
        if resume:
            committed=load_full(resume,agent,env,collector,replay,planner)
            base=committed["step"]
            del committed
        else:
            base,_=load_initial(agent,env,collector,replay,planner,path)
        runner=Rollout(agent,env,collector,replay,planner)
        start=perf_counter()
        for step in range(base,base+count,env.size):
            runner.run_tick(step,min(base+count-step,env.size),StringIO())
        elapsed=perf_counter()-start
        assert runner.update.graph is not None
        state=checkpoint_state(agent,env,collector,replay,planner,step=base+count,updates=base+count-agent.cfg.seed_steps)
        if to_save is not None:
            save(to_save,state,previous=True)
        result=dict(SPS=count/elapsed,seconds=elapsed,env_steps=count,compiled_capture=True)
        env_fields=("maps","ticks","obs","h","c","next_obs","ddr_lives","first_lifecycle","map_instance","replaced","counts")
        contents=dict(model=state["model"], optim=state["optim"], pi=state["pi"],scale=state["scale"],mean=state["mean"],
                      collector=state["collector"],buffer=state["buffer"],steps=state["step"],updates=state["updates"],
                      env={k:state["env"][k] for k in env_fields})
        # Persist a CPU value for comparisons across independent in-memory runs.
        def cpu(o):
            if isinstance(o,dict):
                return {k:cpu(v) for k,v in o.items()}
            if torch.is_tensor(o):
                return o.detach().cpu().clone()
            return o
        return cpu(contents),result
    finally:
        env.close()


def clean():
    gc.collect()
    torch.cuda.empty_cache()


def main():
    reports=HERE/"reports"
    source=json.loads((reports/"engineering.json").read_text())
    if source["status"]!="EQUIVALENCE_PASS":
        raise RuntimeError(f"Compile/capture equivalence failed: {source.get('reason')}")
    configure_device()
    work=Path(os.environ["TMPDIR"])/"stage8_preflight"
    work.mkdir(exist_ok=True)
    initial=work/"seed_1000.pt"
    exploration(output=initial,capacity=4096)
    path=work/"resume.pt"
    report=dict(status="RUNNING",equivalence=source["equivalence"],
                lifecycle=json.loads((reports/"lifecycle.json").read_text()),throughput={})
    write_json(reports/"engineering_preflight.json",report)
    for arm in "AB":
        _,sample=short_run(initial,arm)
        report["throughput"][arm]=sample
        clean()
    reference, speed=short_run(initial,"C",count=128)
    report["throughput"]["C"]=speed
    clean()
    _,_=short_run(initial,"C",to_save=path)
    clean()
    restored,_=short_run(initial,"C",resume=path)
    clean()
    def diff(x,y):
        if isinstance(x,dict):
            assert x.keys()==y.keys()
            return max((diff(x[k],y[k]) for k in x),default=0.)
        if isinstance(x,(tuple,list)):
            return max((diff(a,b) for a,b in zip(x,y,strict=True)),default=0.)
        if isinstance(x,np.ndarray) and x.dtype.kind=="f":
            if np.array_equal(x,y,equal_nan=True):
                return 0.
        if isinstance(x,torch.Tensor) and x.is_floating_point():
            if torch.equal(x.nan_to_num(),y.nan_to_num()) and torch.equal(x.isnan(),y.isnan()):
                return 0.
        return max_diff(x,y)
    checks={k:diff(reference[k],restored[k]) for k in reference}
    report["resume"]={"continuous":128,"split":[64,64],"arm":"C","actor_updates":int(restored["updates"]),
                      "final_replay_rows":int(restored["buffer"]["total_replay_rows"]),
                      "exact":all(v==0 for v in checks.values()),
                      "differences":{k:v if np.isfinite(v) else "Inf" for k,v in checks.items()}}
    report["status"]="PASS" if report["resume"]["exact"] else "FAIL"
    write_json(reports/"engineering_preflight.json",report)
    print("Engineering preflight",report["status"],report["resume"],flush=True)
    if report["status"]!="PASS":
        raise RuntimeError("Interrupted training did not reproduce continuous run")


if __name__=="__main__":
    main()
