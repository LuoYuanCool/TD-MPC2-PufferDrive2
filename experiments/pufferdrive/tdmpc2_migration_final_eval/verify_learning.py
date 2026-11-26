"""Confirm learning and actual planner-driven control from the existing run."""
import json
import statistics

import torch

from migration_inputs import ROOT, STRUCT, checkpoint, observation


def load(path):
    return torch.load(path, weights_only=False, map_location="cpu", mmap=True)


def main():
    start = load(checkpoint("struct_mppi", 500_000))
    final = load(checkpoint("struct_mppi", 10_000_000))
    resume = load(STRUCT/"checkpoints/resume.pt")
    assert (final["step"], final["updates"], resume["step"], resume["updates"]) == (10_000_000,)*4
    groups = dict(encoder=("_encoder",0), dynamics=("_dynamics",1), reward=("_reward",2),
                  termination=("_termination",3), critic=("_Qs",4), target_critic=("_target_Qs_params",None),
                  policy_prior=("_pi","policy"))
    receipts = {}
    for title, (prefix, index) in groups.items():
        model = final["model"]
        keys = [k for k,v in model.items() if k.startswith(prefix+".") and torch.is_tensor(v)]
        assert keys and all(torch.equal(model[k], resume["model"][k]) for k in keys)
        delta = max(float((model[k]-start["model"][k]).abs().max()) for k in keys)
        assert delta>0 and all(bool(torch.isfinite(model[k]).all()) for k in keys)
        row = dict(changed_max_abs_500k_to_10m=delta, tensors=len(keys))
        if index is not None:
            opt = resume["policy_optimizer"] if index=="policy" else resume["optimizer"]
            group = opt["param_groups"][0 if index=="policy" else index]
            states = [opt["state"][k] for k in group["params"]]
            steps = {int(s["step"]) for s in states}
            moment = max(float(s["exp_avg_sq"].max()) for s in states)
            assert steps=={10_000_000} and moment>0
            row.update(adam_steps=steps.pop(), max_exp_avg_sq=moment)
        receipts[title] = row
    with (STRUCT/"logs/training.jsonl").open() as file:
        rows = [json.loads(line) for line in file]
    windows = {}
    for name, low, high in (("450k_to_500k",450_000,500_000),("9950k_to_10m",9_950_000,10_000_000)):
        selected = [r for r in rows if low<r["ego_steps"]<=high]
        metrics = ("consistency_loss","reward_loss","termination_loss","value_loss","total_loss","grad_norm")
        windows[name] = dict(log_points=len(selected), means={k:statistics.mean(r[k] for r in selected) for k in metrics})
    replay = json.loads(observation("struct_mppi",10_000_000).with_suffix(".json").read_text())
    verified = sum(r["verified_target_steps"] for r in replay["scenarios"])
    assert verified == sum(r["episode_length"] for r in replay["scenarios"]) and replay["policy"]=="MPPI"
    result = dict(training_target_steps=final["step"], training_updates=final["updates"], trained_modules=receipts,
                  loss_windows=windows, native_evaluation_target_actions_verified=verified,
                  action_note="Every selected MPPI action matched native target action-buffer contents immediately before c_step.",
                  native_replay_capacity=int(resume["buffer"]["_storage"]["_storage"]["obs"].shape[0]))
    (ROOT/"migration_evidence.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
