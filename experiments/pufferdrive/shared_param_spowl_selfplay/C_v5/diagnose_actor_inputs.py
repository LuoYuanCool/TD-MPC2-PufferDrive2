"""Read-only CPU measurements on saved first-life FIFO snapshots, using training Actor inputs."""
import argparse
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))


def checkpoint(path):
    return torch.load(path, mmap=True, map_location="cpu", weights_only=False)


def cpu_heads(saved):
    from C_v4 import model as source
    from common.world_model import WorldModel
    from structured_agent import StructuredStateEncoder

    cfg, safety = source.load_spowl_cfg_and_safety(lr=3e-4, compile_flag=False, seed=1)
    cfg = replace(cfg, task_dim=source.EMBED)
    driver = source.layout_for_loading(saved["native_layout"])
    model = WorldModel(cfg)
    physical = StructuredStateEncoder(driver, model._encoder["state"][-1])
    model._encoder["state"] = source.BehaviorEncoder(physical, driver.single_observation_space.shape[0])
    model._dynamics = source.StaticConditionDynamics(model._dynamics)
    cost_cfg = replace(cfg, latent_dim=source.PHYSICAL + source.EMBED)
    for name in ("cost_heads", "cost_values"):
        setattr(model, name, source.layers.Ensemble([source.cost_network(cost_cfg) for _ in range(safety["num_c"])]))
    model.target_cost_values = deepcopy(model.cost_values)
    for name in ("lagrange_multiplier", "penalty_multiplier", "cost_limit", "actor_update_count"):
        model.register_buffer(name, torch.zeros_like(saved["model"][name]))
    # All parameters and persistent values are read from disk. No optimizer is constructed.
    model.load_state_dict(saved["model"], strict=True)
    model.requires_grad_(False)
    model.train()
    model.target_cost_values.eval()

    class Heads:
        predictions = source.StructuredSPOWL.predictions
        cost_values = source.StructuredSPOWL.cost_values

    agent = Heads()
    agent.model, agent.cfg = model, cfg
    return agent


def sample(replay, horizon, batches, batch_size, rng):
    starts, lengths = np.asarray(replay["spans"], dtype=np.int64).T
    ends = starts + lengths
    fields = replay["fields"]
    final_indices = (ends - 1) % replay["capacity"]
    arrives = fields["terminated"][final_indices].numpy() == 1
    truncates = fields["truncated"][final_indices].numpy().astype(bool)
    if np.any(~(arrives | truncates)):
        raise ValueError("Saved complete episode has neither boundary flag")
    # Native TD target suppresses bootstrap whenever terminated is true, including simultaneous flags.
    selected = []
    theoretical = {}
    for kind, width in (("global", replay["capacity"]), ("recent", replay["recent_rows"])):
        floor = max(0, replay["total_rows"] - width)
        left = np.maximum(floor, starts)
        choices = ends - left - horizon
        eligible = np.flatnonzero(choices > 0)
        shape = (batches, batch_size // 2)
        if eligible.size:
            eps = eligible[rng.integers(0, len(eligible), size=shape)]
            draw = left[eps] + rng.integers(0, choices[eps])
            terminal_probability = (arrives[eligible] / choices[eligible]).mean()
        elif kind == "recent" and np.any(lengths >= horizon + 1):
            ep = int(np.flatnonzero(lengths >= horizon + 1)[-1])
            eps = np.full(shape, ep)
            draw = np.full(shape, ends[ep] - horizon - 1)
            terminal_probability = float(arrives[ep])
        else:
            raise ValueError("No legal first-life windows")
        selected.append((draw, eps))
        theoretical[kind] = dict(eligible_episodes=int(len(eligible)),
                                 arrival_window_probability=float(terminal_probability),
                                 arrival_actor_input_probability=float(terminal_probability / (horizon + 1)))
    draws, indices = (np.concatenate([p[k] for p in selected], axis=1) for k in (0, 1))
    theoretical["mixture_arrival_actor_input_probability"] = float(np.mean(
        [theoretical[k]["arrival_actor_input_probability"] for k in ("global", "recent")]))
    return draws, indices, starts, ends, arrives, truncates, theoretical


def mean(x):
    return float(np.mean(x)) if len(x) else None


def stats(x, mask):
    return {k:mean(v[mask]) for k,v in x.items()}


@torch.inference_mode()
def diagnose(agent, saved, rep_saved, batches, seed):
    model, cfg = agent.model, agent.cfg
    replay = rep_saved["replay"]
    fields, cap = replay["fields"], replay["capacity"]
    h, bs = int(cfg.horizon), int(cfg.batch_size)
    gc = float(saved["spec"]["cost_discount"])
    wkind = saved["spec"].get("cost_kind", "frame")
    rkind = replay.get("cost_kind", "frame")
    if wkind != rkind or saved["native_layout"] != rep_saved["native_layout"]:
        raise ValueError("Model and FIFO have incompatible label semantics or layout")
    rng = np.random.default_rng(seed)
    draws, epi, starts, ends, arrival, trunc, exact = sample(replay, h, batches, bs, rng)
    arrival_end, timeout_end = arrival[epi], ~arrival[epi]
    retained_floor = max(0, replay["total_rows"] - cap)
    finite = np.full(len(fields["cost"]), np.nan, dtype=np.float64)
    costs = fields["cost"].numpy()
    for ep in np.unique(epi):
        end = ends[ep] - 1
        finite[end % cap] = 0.
        for pos in range(end - 1, max(starts[ep], retained_floor) - 1, -1):
            finite[pos % cap] = costs[(pos+1) % cap] + gc * finite[(pos+1) % cap]
    # Last observation belongs to the outgoing life. Collector stored next_obs_all
    # captured by the native bridge before an automatic respawn/reset.
    def packed(ix):
        return torch.cat((fields["obs"][ix], fields["condition"][ix]), dim=-1)
    results = {k:[] for k in ("reward_q", "cost_value", "finite", "boot", "remaining_steps",
                                  "real_state_reward_q_matched", "real_state_cost_value_matched")}
    for draw, ix_ep in zip(draws, epi):
        row = draw[None, :] + np.arange(h + 1)[:,None]
        ix = row % cap
        final = ends[ix_ep]-1
        terminal_mask = (row == final[None,:]) & arrival[ix_ep]
        if not np.array_equal(fields["terminated"][ix].numpy() == 1, terminal_mask):
            raise ValueError("Terminal alignment mismatch")
        if not (fields["episode"][ix] == fields["episode"][ix][0]).all():
            raise ValueError("Episode boundary in a sampled window")
        z = model.encode(packed(ix[0]), None)
        zs = [z]
        for executed in fields["action"][ix[1:]].unbind(0):
            z = model.next(z, executed, None)
            zs.append(z)
        z_actor = torch.stack(zs)
        # Match Actor: stochastic tanh policy, two sampled decoded online reward Qs
        # with training dropout, and five decoded online CostValues (no dropout).
        before = torch.get_rng_state()
        a, _ = model.pi(z_actor, None)
        q = model.Q(z_actor, a, None, return_type="avg", detach=True)
        c = agent.cost_values(z_actor.flatten(0,1), a.flatten(0,1), detach=True)
        after = torch.get_rng_state()
        # Counterpart on real encoded observations, with matched action noise and Q heads/dropout.
        torch.set_rng_state(before)
        zr = model.encode(packed(ix), None)
        ar, _ = model.pi(zr, None)
        qr = model.Q(zr, ar, None, return_type="avg", detach=True)
        cr = agent.cost_values(zr.flatten(0,1), ar.flatten(0,1), detach=True)
        torch.set_rng_state(after)
        z_final = model.encode(packed(final % cap), None)
        a_final, _ = model.pi(z_final, None)
        continuation = agent.cost_values(z_final, a_final, "target_cost_values").numpy().reshape(-1)
        duration = final[None,:] - row
        g_finite = finite[ix]
        g_boot = g_finite + (~arrival[ix_ep])[None,:] * gc**duration * continuation[None,:]
        for key, value in (("reward_q", q), ("cost_value", c), ("finite", g_finite), ("boot", g_boot),
                           ("remaining_steps", duration), ("real_state_reward_q_matched", qr),
                           ("real_state_cost_value_matched", cr)):
            arr = np.asarray(value).reshape(h+1,bs)
            if not np.isfinite(arr).all():
                raise ValueError(f"Nonfinite {key}")
            results[key].append(arr)
    allv = {k:np.stack(v) for k,v in results.items()}
    terminal = draws[:,None,:] + np.arange(h+1)[None,:,None] == (ends[epi]-1)[:,None,:]
    if terminal[:,:-1].any():
        raise RuntimeError("Only the last window position may be terminal")
    reached = terminal & arrival_end[:,None,:]
    rho = float(cfg.rho)**np.arange(h+1)
    summaries = {}
    for name, episodes in (("arrival",arrival_end), ("timeout",timeout_end)):
        for pos, mask in (("all_actor_inputs",np.broadcast_to(episodes[:,None,:], terminal.shape)),
                          ("actual_final_inputs",terminal & episodes[:,None,:]),
                          ("before_final_inputs",~terminal & episodes[:,None,:])):
            vals = stats(allv,mask)
            for target in ("finite","boot"):
                for pred in ("cost_value", "real_state_cost_value_matched"):
                    delta = (allv[pred] - allv[target])[mask]
                    vals[pred+"_minus_"+target] = mean(delta)
                    vals[pred+"_mae_vs_"+target] = mean(abs(delta))
            summaries[name+"_"+pos] = dict(n=int(mask.sum()), **vals)
    # Each retained, complete first life has equal weight in this separate episode-start
    # diagnostic, including first lives too short to supply an Actor training window.
    # Up to 2,048 per stratum are drawn without replacement with a fixed independent seed.
    starts_report = {}
    episode_rng = np.random.default_rng(seed + 1)
    for outcome, outcome_mask in (("arrival",arrival), ("timeout",~arrival)):
        pool = np.flatnonzero(outcome_mask & (starts >= retained_floor))
        eps = episode_rng.choice(pool, min(2048,len(pool)), replace=False)
        values = {k:[] for k in ("cost_value","finite","boot","undiscounted_cost","steps")}
        for off in range(0, len(eps), bs):
            chosen = eps[off:off + bs]
            begin, final = starts[chosen], ends[chosen]-1
            z = model.encode(packed(begin % cap), None)
            a, _ = model.pi(z,None)
            c = agent.cost_values(z,a,detach=True).numpy().reshape(-1)
            undiscounted, finite_start = [], []
            for first, last in zip(begin,final):
                remaining_cost = costs[np.arange(first + 1,last + 1) % cap]
                undiscounted.append(float(remaining_cost.sum()))
                finite_start.append(float(np.dot(remaining_cost,gc**np.arange(len(remaining_cost)))))
            finite_start = np.asarray(finite_start)
            boot_start = finite_start.copy()
            if outcome == "timeout":
                zlast = model.encode(packed(final % cap),None)
                alast, _ = model.pi(zlast,None)
                vtarget = agent.cost_values(zlast,alast,"target_cost_values").numpy().reshape(-1)
                boot_start += gc**(final-begin)*vtarget
            for key, value in (("cost_value", c), ("finite",finite_start), ("boot",boot_start),
                               ("undiscounted_cost",undiscounted), ("steps",final-begin)):
                values[key].extend(value)
        row = {k:mean(v) for k,v in values.items()}
        for target in ("finite","boot"):
            delta = np.asarray(values["cost_value"])-np.asarray(values[target])
            row["prediction_minus_"+target] = mean(delta)
            row["mae_vs_"+target] = mean(abs(delta))
        starts_report[outcome] = dict(complete_retained_episodes=len(pool), n=len(eps), **row)
    n = int(terminal.size)
    shares = dict(n_actor_inputs=n, arrival_end_inputs=int(reached.sum()), fraction=float(reached.mean()),
                  by_position=[dict(t=t,n=int(reached[:,t].sum()),denominator=int(batches*bs)) for t in range(h+1)],
                  rho_weighted_reward_objective_fraction=float((reached * rho[None,:,None]).sum() /
                                                              (batches * bs * rho.sum())))
    return dict(checkpoint_world_steps=saved["training_world_steps"], replay_world_steps=rep_saved["training_world_steps"],
                replay_occupied_rows=len(fields["cost"]), horizon=h, batch_size=bs, batches=batches,
                sample_seed=seed, gamma_cost=gc, cost_kind=rkind, n_distinct_sampled_episodes=int(np.unique(epi).size),
                sampled_windows=batches*bs, sampled_arrival_windows=int(arrival_end.sum()),
                sampled_timeout_windows=int(timeout_end.sum()), sampled_both_flags_windows=int((arrival_end & trunc[epi]).sum()),
                theoretical_terminal_incidence=exact, sample_terminal_incidence=shares, by_outcome=summaries,
                complete_episode_starts=starts_report,
                actual_checkpoint_last_metrics={k:saved["last_metrics"].get(k) for k in
                                               ("cost_batch","policy_predicted_cost","reward_q_mean","actual_cost","cvalue_target")},
                interpretation={
                    "snapshot":"Diagnostic draws from the saved global/recent equal mixture with a separate seed. Historical optimizer batches or actions are not logged; w.r.t. the old model update, latents and scores are computed with the same post-snapshot weights.",
                    "actor":"H+1 inputs are encode(obs_0), then H steps of learned dynamics with executed replay actions. Actor samples a fresh action at each input. Reward Q averages two sampled heads; unweighted CostValue averages five; reward objective weights rho^t.",
                    "final":"A true arrival flag indicates the real, outgoing row aligned to the Actor input. G_finite=0 at the last real observation. Separate real_state_* scores use the real encoder with common policy noise, Q head draw and dropout.",
                    "cost":"Finite uses saved outgoing labels up to the end of the recorded first life; excludes any cost on the transition that already led into the queried observation. For natural arrival the remaining target ends there. For timeout G_boot adds gamma_C^remaining times target five-head CostValue on the real outgoing final observation under a sampled policy action. It estimates continuation beyond recorded time; it is not an observed cost. Future actions in the finite return follow the replay behavior, not the newly sampled Actor actions.",
                    "real_q":"Reward Q is reported unscaled, before the historical Actor RunningScale. last_metrics.reward_q_mean if present reports horizon position 0 and should not be compared as a terminal mean."
                })


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True, help="Weights-only or full C_v4/C_v5 file")
    p.add_argument("--replay", type=Path, help="Full snapshot; default is the checkpoint")
    p.add_argument("--label", required=True)
    p.add_argument("--batches", type=int, default=32)
    p.add_argument("--seed", type=int, default=20261212)
    p.add_argument("--threads", type=int, default=2)
    args = p.parse_args()
    if args.batches < 1 or args.threads < 1 or Path(args.label).name != args.label:
        p.error("Expected positive batches/threads and a file-safe label")
    wp = args.checkpoint.resolve()
    rp = args.replay.resolve() if args.replay else wp
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(args.seed)
    saved = checkpoint(wp)
    rep = checkpoint(rp) if rp != wp else saved
    if not isinstance(rep.get("replay"),dict):
        p.error("No serialized FIFO; pass --replay and explicitly identify the transfer cohort.")
    agent = cpu_heads(saved)
    out = diagnose(agent, saved, rep, args.batches, args.seed)
    out.update(weights_path=str(wp), replay_path=str(rp), same_checkpoint_and_replay=wp == rp)
    folder = ROOT/"analysis/actor_inputs"
    folder.mkdir(parents=True, exist_ok=True)
    path=folder/(args.label+".json")
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, indent=2, allow_nan=False)+"\n")
    tmp.replace(path)
    print(path, json.dumps(out["sample_terminal_incidence"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
