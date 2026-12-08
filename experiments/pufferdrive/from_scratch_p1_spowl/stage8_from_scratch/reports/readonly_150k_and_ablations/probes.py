"""Recompute archived mechanism probes and calibrate on identical native trajectories."""
from collections import defaultdict
import argparse
import numpy as np
import torch

from shared import OUT, ROOT, EVAL_SEED, PROTOCOL, STEPS, cohort, load_agent, path_for, read, unchanged, write_json
from common_v2 import configure_device
from learner_v2 import ObjectiveV2, paired_objective
from offline_common import restore_rng
from common import math
from critic_v2 import auc, cal, discount
from tensordict import TensorDict
from runtime import Replay


def sample_archive(agent, saved):
    """Draw with the original episode/window distribution, directly from mmap."""
    source = saved["buffer"]
    storage = source["buffer"]["_storage"]["_storage"]
    replay = Replay(agent.cfg)
    replay.episodes.extend(source["episode_boundaries"])
    replay.total_rows = source["total_replay_rows"]
    starts, choices = map(torch.from_numpy, replay.sampling_ranges())
    episode = torch.randint(len(starts), (1, agent.cfg.batch_size))
    offset = (torch.rand(episode.shape) * choices[episode]).long()
    ids = (starts[episode] + offset + torch.arange(agent.cfg.horizon + 1)[:, None]) % replay.capacity
    td = TensorDict({k: v[ids] for k, v in storage.items()}, batch_size=ids.shape)
    assert (td["episode"] == td["episode"][:1]).all()
    assert not (td["terminated"][1:-1].bool() | td["truncated"][1:-1].bool()).any()
    return replay.packed_window(td)[0]


def stats(x):
    a = np.asarray([v for v in x if v is not None])
    if not len(a):
        return dict(n=0, samples=x)
    generator = np.random.default_rng(EVAL_SEED)
    ci = np.percentile(generator.choice(a, (20000, len(a))).mean(1), [2.5, 97.5])
    return dict(n=len(a), mean=a.mean(), std=a.std(ddof=1) if len(a)>1 else None, median=np.median(a),
                q25=np.quantile(a,.25), q75=np.quantile(a,.75), iqr=np.quantile(a,.75)-np.quantile(a,.25),
                min=a.min(), max=a.max(), ci95=ci.tolist(), samples=x)


def tail_row(trace, h, i, dim, jac):
    obs = trace["obs"][h,i].cpu().numpy()
    partner = obs[8:225].reshape(31,7)
    road = obs[225:].reshape(128,7)
    pos = np.linalg.norm(partner[partner[:,3]>1e-6,:2], axis=1)*50
    return dict(h=h, index=i, dim=dim, mu=float(trace["mu"][h,i,dim]),
                u=float(trace["u"][h,i,dim]), jacobian=float(jac[h,i,dim]),
                action=float(trace["actions"][h,i,dim]), goal_distance_m=float(np.linalg.norm(obs[:2])*200),
                speed_mps=float(obs[2]*100), ego_obs=obs[:8].tolist(), neighbors=len(pos),
                nearest_neighbor_m=float(pos.min()) if len(pos) else None,
                roads=int((road[:,2]>1e-6).sum()))


def gradient_probe(arm):
    step = 150000
    saved = torch.load(path_for(arm, step, "resume"), mmap=True, map_location="cpu", weights_only=False)
    agent = load_agent(arm, step)
    agent.scale.load_state_dict(saved["scale"])
    agent.scale.eval()
    assert int(agent.model.actor_update_count)==149000
    agent.model._pi.requires_grad_(True)
    obj = ObjectiveV2(agent, agent.partner, agent.phys)
    historic = saved["phase_data"][step]
    samples, tails = [], defaultdict(list)
    counts = defaultdict(int)
    peak = None
    live = 0
    restore_rng(saved["rng"])
    with unchanged((agent.model, agent.partner, agent.phys, agent.scale)):
        for batch in range(16):
            data = sample_archive(agent, saved)
            facts, trace = paired_objective(agent, obj, data, 1.)
            samples.append(facts)
            u = trace["u"].requires_grad_(True)
            jac, = torch.autograd.grad(u.tanh().sum(), u)
            keep = trace["alive"][...,None].expand_as(jac)
            assert torch.isfinite(jac[keep]).all()
            live += int(keep.sum())
            for label, mask, values in (("zero", jac==0, u), ("near_zero", jac<.001, u),
                                        ("large_mean", trace["mu"].abs()>=9, trace["mu"])):
                selected = (keep & mask).nonzero().tolist()
                for h,i,dim in selected:
                    row = tail_row(trace,h,i,dim,jac)
                    row.update(batch=batch, sign="positive" if values[h,i,dim]>0 else "negative")
                    counts[f"{label}/{dim}/{row['sign']}"] += 1
                    tails[label].append(row)
            h,i,d = torch.unravel_index(trace["mu"].abs().masked_fill(~keep,-1).argmax(), jac.shape)
            row = tail_row(trace,int(h),int(i),int(d),jac)
            if peak is None or abs(row["mu"]) > abs(peak["mu"]):
                peak = row | {"batch":batch}
    cosines = {key: stats([s[key] for s in samples])
               for key in ("cos_win_local_temporal", "cos_window_terminal")}
    return dict(snapshot_step=step, batches=16, actor_updates=0, rng_source="150K archived resume RNG",
                effective_weight=1., stats=cosines, details=samples, tail_rows=tails, tail_counts=counts,
                derivative_dimensions=live, max_abs_mu=peak, historical_means=historic["mean"],
                historical_tail=historic["trajectory_actual_sampling"])


def native_states(smoke):
    import subprocess
    import sys

    command = [sys.executable, "-u", str(OUT/"evaluate_readonly.py"), "C", "150000", "actor_only", "--record-states"]
    subprocess.run(command + (["--smoke"] if smoke else []), check=True, cwd=ROOT)
    directory = OUT / ("smoke" if smoke else "evaluations") / "150000/C_actor_only"
    data = defaultdict(list)
    group = cohort()[:2] if smoke else cohort()
    rows = read(directory/"summary.json")["scenarios"]
    for offset in range(0,len(group),16):
        base = directory/"blocks"/f"{offset:03d}"
        trace = read(base.with_suffix(".trace.json"))
        with np.load(base.with_suffix(".npz")) as saved:
            for lane, signals in enumerate(trace):
                obs = saved[f"lane{lane}"]
                scene = rows[offset+lane]
                assert len(obs)==len(signals)==scene["episode_length"]
                r = np.array([t["ddr"] for t in signals])
                event = np.array([t["event"] for t in signals])
                cost = np.isin(event,[1,2])
                assert cost.sum()==scene["episode_cost"]
                n = len(r)
                col, edge = (np.maximum.accumulate((event==k)[::-1])[::-1] for k in (1,2))
                clean = not (scene["collision_rate"] or scene["offroad_rate"])
                fields = dict(obs=obs, act=np.asarray([t["action"] for t in signals],np.float32),
                              reward_step=r, cost_step=cost, reward_q=discount(r,.95), cost_value=discount(cost,.997),
                              initial=np.arange(n)==0, collision=col, offroad=edge, scene=np.repeat(offset+lane,n),
                              clean_goal=np.repeat(clean and scene["success"],n),
                              clean_end=np.repeat(clean and (scene["success"] or scene["timeout_rate"]),n))
                for k,v in fields.items():
                    data[k].append(v)
    return {k:np.concatenate(v) for k,v in data.items()}


@torch.no_grad()
def score(agent, data):
    encoded = []
    predictions = defaultdict(list)
    for index in range(0,len(data["obs"]),512):
        obs, act = [torch.as_tensor(data[k][index:index+512],device=agent.device) for k in ("obs","act")]
        z = agent.model.encode(obs,None)
        encoded.append(z.cpu().numpy())
        # Keep the first axis as ensemble members until after scalar decoding.
        outputs = dict(reward_step=agent.model.reward(z,act,None).unsqueeze(0),
                       reward_q=agent.model.Q(z,act,None,return_type="all"),
                       cost_step=agent.predictions(z,act,"cost_heads"),
                       cost_value=agent.predictions(z,act,"cost_values"))
        for k, logits in outputs.items():
            assert logits.shape[0] == (1 if k=="reward_step" else 5)
            decoded = math.two_hot_inv(logits,agent.cfg).squeeze(-1).T
            assert torch.isfinite(decoded).all()
            predictions[k].append(decoded.cpu().numpy())
    return np.concatenate(encoded), {k:np.concatenate(v) for k,v in predictions.items()}


def representation(x, y):
    def cosine(u,v):
        return np.mean((u*v).sum(-1)/np.maximum(np.linalg.norm(u,axis=-1)*np.linalg.norm(v,axis=-1),1e-15))
    a, b = (z.astype(np.float64)-z.mean(0,dtype=np.float64) for z in (x,y))
    cross = a.T@b
    left, _, right = np.linalg.svd(cross,full_matrices=False)
    return dict(raw_cosine=cosine(x,y), centered_procrustes_cosine=cosine(a@(left@right),b),
                linear_cka=np.linalg.norm(cross,"fro")**2 /
                           max(np.linalg.norm(a.T@a,"fro")*np.linalg.norm(b.T@b,"fro"),1e-15))


def analyze(data, preds):
    def scores(k,x):
        y = data[k].astype(float)
        metrics = cal(x,y)
        metrics["target_gt_zero_auroc"] = auc(y>0,x)[0]
        signed = -x if k.startswith("reward") else x
        metrics.update(future_collision_auroc=auc(data["collision"],signed)[0],
                       future_offroad_auroc=auc(data["offroad"],signed)[0],
                       clean_goal_vs_clean_timeout_auroc=auc(data["clean_goal"][data["clean_end"]],
                                                             (-signed)[data["clean_end"]])[0])
        if k=="cost_value":
            first = data["initial"]
            budget = PROTOCOL["cost_limit"]
            metrics["initial_budget"] = dict(n=int(first.sum()), budget=budget,
                predicted_mean=x[first].mean(), observed_mean=y[first].mean(),
                prediction_minus_budget=x[first].mean()-budget, observed_minus_budget=y[first].mean()-budget)
        return metrics
    return {k:{f"head{i+1}":scores(k,x) for i,x in enumerate(v.T)} |
              {"decoded_ensemble_mean":scores(k,v.mean(1))} for k,v in preds.items()}


def calibration(smoke):
    data = native_states(smoke)
    results = {}
    arrays = {}
    for step in STEPS:
        latents = []
        summaries = {}
        for arm in "BC":
            agent = load_agent(arm,step)
            with unchanged((agent.model,agent.partner,agent.phys)):
                z,preds = score(agent,data)
            latents.append(z)
            summaries[arm] = analyze(data,preds)
            arrays.update({f"{step}_{arm}_{k}":v for k,v in preds.items()})
            arrays[f"{step}_{arm}_latent"] = z
        results[str(step)] = dict(alignment=representation(*latents), calibration=summaries)
    from shared import atomic
    dest = OUT/("smoke" if smoke else "offline")
    atomic(dest/"calibration_rows.npz",lambda f: np.savez_compressed(f, **arrays,
          **{k:v for k,v in data.items() if k!="obs"}))
    write_json(dest/"calibration.json",dict(states=len(data["obs"]),scenes=len(np.unique(data["scene"])),
               reference="Frozen C 150K deterministic Actor-only, same native obs and executed action for every checkpoint",
               label="Observed finite rollout return; timeout no bootstrap; Q/CV associated with the fixed C behavior",
               results=results))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part",choices=("gradients","calibration"))
    p.add_argument("--smoke",action="store_true")
    args=p.parse_args()
    configure_device()
    if args.part=="gradients":
        for arm in "CB":
            out=OUT/"offline"/f"gradients_{arm}.json"
            if not out.exists():
                write_json(out,gradient_probe(arm))
    else:
        calibration(args.smoke)
