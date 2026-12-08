"""Verify initialization parity, graph updates and exact 32+32 recovery."""
from copy import deepcopy
import gc
from io import StringIO
import os
from pathlib import Path

import numpy as np
import torch

from common_v2 import (SHARED,INITIAL,PREFLIGHT,Replay,make_env,Planner,LifecycleCollector,Rollout,
                       configure_device,save,write_json)
from runtime import checkpoint_state,load_initial,load_full,pack,StrictCapture,model_state,restore_model
from offline_common import rng_state,restore_rng
from objective_v2 import ObjectiveV2,check_bounds,install_policy,assert_sample,sat
from learner_v2 import cut_config,make_v2,paired_objective
from engineering05 import max_diff


class Rig:
    def __init__(self,arm,*,fused=True,resume=None):
        self.actor,_=make_v2(arm,fused=fused)
        cfg=self.actor.cfg
        self.env=make_env(cfg)
        self.collector=LifecycleCollector(self.env)
        self.replay=Replay(cfg)
        self.planner=Planner(self.actor,self.env.size)
        if resume is None:
            self.step,_=load_initial(self.actor,self.env,self.collector,self.replay,self.planner,INITIAL)
        else:
            state=load_full(resume,self.actor,self.env,self.collector,self.replay,self.planner)
            assert state["v2_settings"]==cut_config()
            self.step=state["step"]
        check_bounds(self.actor.model)
        assert self.planner.model is self.actor.model
        self.run=Rollout(self.actor,self.env,self.collector,self.replay,self.planner)

    def step_count(self,count):
        log=StringIO()
        for _ in range(count//self.env.size):
            self.run.run_tick(self.step,self.env.size,log)
            self.step+=self.env.size
        assert self.run.update.graph is not None
        check_bounds(self.actor.model)

    def state(self):
        s=checkpoint_state(self.actor,self.env,self.collector,self.replay,self.planner,step=self.step,updates=self.step-1000)
        return dict(s,v2_settings=cut_config())

    def close(self):self.env.close()


def check_state(a,b):
    numeric=lambda x: torch.is_tensor(x) and x.is_floating_point()
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        return max((check_state(a[k],b[k]) for k in a),default=0.)
    if isinstance(a,(tuple,list)):
        return max((check_state(x,y) for x,y in zip(a,b,strict=True)),default=0.)
    if numeric(a):
        torch.testing.assert_close(a,b,rtol=0,atol=0,equal_nan=True)
        return 0.
    if isinstance(a,np.ndarray) and a.dtype.kind=="f" and np.array_equal(a,b,equal_nan=True):
        return 0.
    return max_diff(a,b)


def cpu(x):
    if isinstance(x,dict):return {k:cpu(v) for k,v in x.items()}
    if torch.is_tensor(x):return x.detach().cpu().clone()
    return deepcopy(x)


def significant_state(rig):
    s=rig.state()
    keys=("maps","ticks","obs","h","c","next_obs","ddr_lives","first_lifecycle","map_instance","counts")
    s["env"]={k:s["env"][k] for k in keys}
    return cpu(s)


def matching_start():
    states=[]
    for arm in ("B","C"):
        r=Rig(arm,fused=False)
        try:
            states.append(significant_state(r))
        finally:r.close()
    a,b=states
    a.pop("arm");b.pop("arm")
    keys=("model","optim","pi","scale","rng","env","collector","buffer","mean")
    diff={k:check_state(a[k],b[k]) for k in keys}
    assert max(diff.values())==0.,diff
    assert a["updates"]==b["updates"]==0
    return dict(differences=diff,steps=a["step"],rows=a["buffer"]["total_replay_rows"],
                native_snapshot=True,same_background_RNN=True,replay_instantiated_independently=True)


def float32_probe():
    x=torch.tensor([2.2,3.,5.,9.,25.],device='cuda',dtype=torch.float32,requires_grad=True)
    y=x.tanh()
    jac,=torch.autograd.grad(y.sum(),x)
    recovery,=torch.autograd.grad(sat(x[:,None]).sum(),x)
    assert x.dtype==torch.float32 and recovery[-1]>0 and torch.isfinite(recovery).all()
    return [dict(mu_abs=float(a),tanh=float(b),jacobian=float(c),presat_derivative=float(d),exact_zero=bool(c==0))
            for a,b,c,d in zip(x.detach().tolist(),y.detach().tolist(),jac.tolist(),recovery.tolist(),strict=True)]


def gradient_gate():
    rig=Rig("C",fused=False)
    try:
        a=rig.actor
        obj=ObjectiveV2(a,a.partner,a.phys)
        data,*_=pack(rig.replay)
        out,_=paired_objective(a,obj,data,0.,check=True)
        return out
    finally:rig.close()


def capture_equivalence(arm):
    a=Rig(arm,fused=False)
    b=Rig(arm,fused=True)
    try:
        shared=pack(a.replay)
        for _ in range(3):
            a.actor.update_batch(*shared)
        state=cpu(model_state(a.actor))
        rng=rng_state()
        restore_model(b.actor,state)
        for rig in (a,b):
            check_bounds(rig.actor.model)
            rig.actor.terminal_weight.fill_(.5)
        # Instantiate the same differentiable physical graph before capture.
        from engineering05 import prime_physics
        prime_physics(b.actor,shared)
        # Prime the exact critic/Actor autograd specialization before entering
        # CUDA capture, then restore all model, Adam and RNG state.
        restore_rng(rng)
        b.actor.update_batch(*shared)
        torch.cuda.synchronize()
        restore_model(b.actor,state)
        def captured_update(*args):
            try:
                return b.actor.update_batch(*args)
            except BaseException:
                import traceback
                traceback.print_exc()
                raise
        capture=StrictCapture(captured_update,b.actor.device)
        capture.warmup=0
        restore_rng(rng)
        eager=a.actor.update_batch(*shared)
        torch.cuda.synchronize()
        target=cpu(model_state(a.actor))
        ret={k:v.detach().cpu().clone() for k,v in eager.items()}
        restore_rng(rng)
        got=capture(*shared)
        torch.cuda.synchronize()
        assert capture.graph is not None
        state_got=cpu(model_state(b.actor))
        delta={k:max_diff(state_got[k],target[k]) for k in ("model","optim","pi","scale")}
        delta["loss"]=max_diff(ret,{k:v.cpu() for k,v in got.items()})
        assert delta["model"]<1e-5 and delta["loss"]<1e-5,delta
        return delta
    finally:
        a.close();b.close()


def exact_resume():
    path=Path(os.environ["TMPDIR"])/"v2_unsat_preflight_resume.pt"
    results={}
    for mode in ("direct","before","after"):
        r=Rig("C",resume=path if mode=="after" else None)
        try:
            r.step_count(64 if mode=="direct" else 32)
            if mode=="before":
                save(path,r.state())
            else:
                results[mode]=significant_state(r)
        finally:
            r.close()
            del r
            gc.collect()
            torch.cuda.empty_cache()
    # Native opaque address fields are compared through subsequent actions,
    # observations, PPO states, Collector contents, and resulting Replay.
    d={k:check_state(results["direct"][k],results["after"][k]) for k in results["direct"]}
    assert max(d.values())==0.,d
    return dict(exact=True,continuous=64,split=[32,32],updates=64,differences=d,graph_recaptured=True,
                frozen_settings=cut_config())


def main():
    if PREFLIGHT.exists():
        import json
        if json.loads(PREFLIGHT.read_text()).get("status")=="PASS":return
    configure_device()
    state={"status":"RUNNING","formal_updates":0}
    try:
        for name,f in (("initial_parity",matching_start),("fp32_tanh",float32_probe),
                       ("B_C_gradient",gradient_gate),
                       ("cuda_graph_equivalence",lambda:{a:capture_equivalence(a) for a in ("B","C")}),
                       ("atomic_resume",exact_resume)):
            state[name]=f()
            write_json(PREFLIGHT,state)
            print("preflight",name,"passed",flush=True)
        state["status"]="PASS"
    except BaseException as exc:
        state.update(status="FAIL",reason=repr(exc))
        raise
    finally:
        write_json(PREFLIGHT,state)


if __name__=="__main__":main()
