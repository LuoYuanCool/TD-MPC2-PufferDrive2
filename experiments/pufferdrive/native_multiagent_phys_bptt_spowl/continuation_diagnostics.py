"""Read the completed continuations and document their restore and training traces."""
import json
from pathlib import Path

import numpy as np

from experiment_io import OUT, SPOWL, dump, load, read

START=10_000_000
RUNS=("SPOWL_10M","B0_spowl_cont","B1_phys_bptt","B2_phys_detached")
MODES=("actor_only","reward_mppi","full_spowl")
KEYS=("lagrange_multiplier","penalty_multiplier","policy_predicted_cost","predicted_cost",
      "constraint_violation","actual_cost","frac_psi_active","pi_scale","pi_grad_norm",
      "total_loss","consistency_loss","reward_loss","value_loss","termination_loss","cost_loss",
      "cost_value_loss","pi_loss","bptt_loss","spowl_pi_grad_norm","bptt_pi_grad_norm",
      "grad_cosine_spowl_bptt","combined_pi_grad_norm")


def eval_path(run,mode):
    tag=START if run==RUNS[0] else 10_200_000
    return OUT/run/"evaluations"/mode/f"step-{tag:08d}.json"


def state_metadata(source):
    assert (source["step"],source["updates"],source["simulator"]["measured_steps"])==(START,)*3
    model=source["model"]
    store=source["buffer"]["_storage"]
    assert store["_len"]==len(store["_storage"]["obs"])==1_000_000
    opts={}
    for name in ("optimizer","policy_optimizer"):
        state=source[name]
        assert state["param_groups"] and state["state"]
        moments=[v for v in state["state"].values() if "exp_avg" in v and "exp_avg_sq" in v and "step" in v]
        assert len(moments)==len(state["state"])
        opts[name]=dict(adam_tensors=len(moments),adam_update_counts=sorted({int(x["step"]) for x in moments}),
                        learning_rates=[group["lr"] for group in state["param_groups"]])
    sim=source["simulator"]
    assert set(("maps","ticks","actors","buffers","h","c","obs","rng","libc","ddr_lives"))<=sim.keys()
    assert len(sim["maps"])==len(sim["ticks"])==len(sim["actors"])==len(sim["ddr_lives"])==16
    coll=source["collector"]
    assert set(("obs","actions","rewards","term","trunc","event"))<=coll["arrays"].keys()
    assert set(("torch_rng","cuda_rng","numpy_rng","python_rng","libc"))<=source["rng"].keys()
    assert tuple(source["plan_mean"].shape)==(3,16,2)
    return dict(steps=source["step"],updates=source["updates"],replay=dict(stored_rows=int(store["_len"]),
                    episodes=source["episodes"],total_rows=source["total_replay_rows"],
                    fields=list(store["_storage"].keys()),boundaries=len(source["episode_boundaries"])),
                optimizers=opts,running_scale={k:v.tolist() for k,v in source["scale"].items()},
                multipliers={k:float(model[k]) for k in ("lagrange_multiplier","penalty_multiplier","cost_limit","actor_update_count")},
                simulator=dict(lanes=len(sim["maps"]),ticks=sim["ticks"].tolist(),fields=list(sim),
                               background_lstm_h=list(sim["h"].shape),background_lstm_c=list(sim["c"].shape)),
                collector=dict(arrays=list(coll["arrays"]),trip_fields=list(coll["trips"])),
                mppi_previous_mean_shape=list(source["plan_mean"].shape),
                random_states=list(source["rng"]))


def jsonl(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def trial(run,source_path,config):
    root=OUT/run
    data=jsonl(root/"logs/training.jsonl")
    episodes=jsonl(root/"logs/episodes.jsonl")
    meta=read(root/"logs/complete.json")
    saved=load(root/"checkpoints/final.pt")
    assert meta["start"]==START and meta["steps"]==meta["updates"]==200_000
    assert saved["configuration"]["source_checkpoint"]==str(source_path)
    assert all(saved["configuration"][k]==v for k,v in config.items())
    assert data[-1]["step"]==data[-1]["updates"]==saved["step"]==saved["updates"]==10_200_000
    segments=[]
    for a in (0,50_000,100_000,150_000):
        hi=START+a+50_000
        lo=START+a
        points=[r for r in data if lo<r["step"]<=hi]
        trips=[r for r in episodes if lo<r["ego_steps"]<=hi]
        summary={}
        for k in KEYS:
            vals=[r["latest"][k] for r in points if k in r["latest"]]
            if vals:
                summary[k]=dict(mean=float(np.mean(vals)),first=vals[0],last=vals[-1],
                                minimum=float(np.min(vals)),maximum=float(np.max(vals)))
        ends=[r for r in points if "frac_psi_active" in r["update_means"]]
        weights=np.diff([lo,*[r["updates"] for r in ends]])
        assert len(ends)>0 and sum(weights)==50_000
        means={k:float(np.average([r["update_means"][k] for r in ends],weights=weights)) for k in ends[0]["update_means"]}
        elapsed=points[-1]["seconds"]-(data[data.index(points[0])-1]["seconds"] if lo>START else 0.)
        segments.append(dict(relative_end=a+50_000,updates=50_000,seconds=elapsed,end_of_interval_samples=summary,
                    averaged_per_optimizer_update=means,ended_episodes=len(trips),
                    ended_episode_speed_mps=float(np.average([r["average_speed"] for r in trips],
                                           weights=[r["episode_length"] for r in trips]))))
    return dict(source_path_verified=True,restore_inputs_match_source_configuration=True,complete=meta,
                final_training_configuration=saved["configuration"],trends=segments,training_rows=data)


def main():
    source_path=SPOWL/"checkpoints/resume.pt"
    source=load(source_path)
    start=jsonl(SPOWL/"logs/training.jsonl")[-1]
    assert start["ego_steps"]==START
    trial_runs=[r for r in RUNS[1:] if (OUT/r/"logs/complete.json").exists()]
    assert trial_runs[:2]==list(RUNS[1:3])
    out=dict(source_path=str(source_path),source=state_metadata(source),source_last_training_row=start,
             training={},evaluations={},
             speed_definition="Length-weighted average speed in finished target episodes, grouped by their finishing step.")
    for run in trial_runs:
        out["training"][run]=trial(run,source_path,source["configuration"])
    for run in (RUNS[0],*trial_runs):
        out["evaluations"][run]={}
        for mode in MODES:
            p=eval_path(run,mode)
            if p.exists():
                data=read(p)
                out["evaluations"][run][mode]={k:data[k] for k in (
                    "step","mode","evaluation_seed","metrics","outside","discounted_cost","outside_discounted_cost",
                    "predictions","planning","numeric_failures") if k in data}
    dump(OUT/"results/continuation_diagnostics.json",out)
    print("Verified restore inputs and extracted completed logs and evaluator fields.",flush=True)


if __name__=="__main__":
    main()
