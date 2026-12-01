"""Frozen latent objectives, action finite differences, and dry-run Actor gradients."""
import json
from itertools import product

import numpy as np
import torch

from collect import HORIZONS, OUT, RAW, model, write_csv
from common import math
from spowl_agent import lagrangian

SAMPLE_SEED = 20261128
DELTAS = (0.02, 0.05)
DIRECTIONS = ("reward", "cost", "random_1", "random_2")
CASES = [(h, d, key) for h, d, key in product(HORIZONS, DELTAS, DIRECTIONS)]
STRATA = ("pre_collision", "pre_offroad", "near_lead", "near_edge", "normal")
SAMPLES_PER_STRATUM = 16


def cpu(x):
    return x.detach().cpu().numpy()


def tensor(agent, x):
    return torch.as_tensor(x, device=agent.device)


def quant(x):
    x = np.asarray(x, dtype=float)
    finite = x[np.isfinite(x)]
    return dict(n=len(x), nonfinite=int(len(x)-len(finite)), zeros=int((finite < 1e-10).sum()),
                median=float(np.median(finite)) if len(finite) else None,
                p95=float(np.percentile(finite, 95)) if len(finite) else None,
                maximum=float(finite.max()) if len(finite) else None)


def binary_ranking(y, p):
    # Aggregate equal probabilities before calculating AP and the ROC integral.
    order = np.argsort(-p, kind="stable")
    split = np.r_[np.flatnonzero(np.diff(p[order])), len(p)-1]
    true_pos = np.cumsum(y[order])[split]
    false_pos = split + 1 - true_pos
    recall = true_pos/y.sum()
    precision = true_pos/(split+1)
    ap = (np.diff(np.r_[0.,recall])*precision).sum()
    fpr = false_pos/(len(y)-y.sum())
    auc = np.trapz(np.r_[0.,recall],np.r_[0.,fpr])
    return float(ap), float(auc)


def mean_actor(agent, z):
    # WorldModel.pi's deterministic mean, with its Gaussian draw left out.
    return agent.model._pi(z).chunk(2, dim=-1)[0].tanh()


def heads(agent, z, a, pairs):
    q = math.two_hot_inv(agent.model.Q(z, a, None, return_type="all"), agent.cfg)[..., 0].T
    return q.gather(1, pairs).mean(1)


def local(agent, z, a):
    r = math.two_hot_inv(agent.model.reward(z, a, None), agent.cfg)[..., 0]
    c = agent.cost_values(z, a, "cost_heads")[..., 0]
    return r, c


def objective(agent, z, horizon, pairs, actions=None):
    """Count the incoming reward/cost before applying the native planning gate."""
    alive = torch.ones(len(z), device=z.device, dtype=torch.bool)
    reward = torch.zeros_like(alive, dtype=z.dtype)
    cost = torch.zeros_like(reward)
    gates = []
    for t in range(horizon):
        a = mean_actor(agent, z) if actions is None else actions[:, t]
        r, c = local(agent, z, a)
        reward = reward + agent.discount**t * torch.where(alive, r, 0.)
        cost = cost + agent.cost_discount**t * torch.where(alive, c, 0.)
        z = agent.model.next(z, a, None)
        alive = alive & (agent.model.termination(z, None).detach().squeeze(-1) <= .5)
        gates.append(alive)
    a = mean_actor(agent, z)
    q = heads(agent, z, a, pairs)
    cv = agent.cost_values(z, a)[..., 0]
    terminal_r = agent.discount**horizon * torch.where(alive, q, 0.)
    terminal_c = agent.cost_discount**horizon * torch.where(alive, cv, 0.)
    values = torch.stack((reward + terminal_r, cost + terminal_c, reward, cost, terminal_r, terminal_c), 1)
    return values, torch.stack(gates, 1)


def geometry(obs, layout):
    start = layout["ego_features"]
    stop = start + layout["max_partner_objects"] * layout["partner_features"]
    cars = obs[:, start:stop].reshape(len(obs), -1, layout["partner_features"])
    dx, dy = cars[:, :, 0] * 50, cars[:, :, 1] * 50
    gap = dx - (obs[:, None, 4] + cars[:, :, 3]) * 15
    lead = ((cars[:, :, 2] > 0) & (dx > 0) & (abs(dy) < 2.2) & (cars[:, :, 4] > .6))
    lead_gap = np.where(lead, np.maximum(gap, 0), np.inf).min(1)
    roads = obs[:, stop:].reshape(len(obs), -1, layout["road_features"])
    mid = roads[:, :, :2] * 50
    direction = roads[:, :, 4:6]
    half_length = roads[:, :, 2] * 100
    along = np.clip(-(mid * direction).sum(-1), -half_length, half_length)
    dist = np.linalg.norm(mid + along[:, :, None] * direction, axis=-1)
    edge_gap = np.where((roads[:, :, 6] == 2) & (half_length > 0), dist, np.inf).min(1)
    return lead_gap, edge_gap


def choose(layout, files):
    rng = np.random.default_rng(SAMPLE_SEED)
    buckets = {s: [] for s in STRATA}
    for file in files:
        with np.load(file) as d:
            offset = int(file.stem.split("-")[-1])
            for i, n in enumerate(d["length"]):
                if n < 5 or d["start"][i] < 2:
                    continue
                obs = d["obs"][i, :n]
                scene = str(d["scenario_id"][i])
                event = d["event"][i, :n]
                lead_gap, edge_gap = geometry(obs, layout)
                options = {s: [] for s in STRATA}
                for t in range(n - 4):
                    if obs[t, 6] or (t and event[t-1]) or obs[t, 2] < 0:
                        continue
                    urgent = event[t:t+3]
                    if urgent.any():
                        kind = "pre_collision" if urgent[np.flatnonzero(urgent)[0]] == 1 else "pre_offroad"
                    elif lead_gap[t] < 12:
                        kind = "near_lead"
                    elif edge_gap[t] < 2.5:
                        kind = "near_edge"
                    elif not event.any() and lead_gap[t] >= 15 and edge_gap[t] >= 3 and obs[t, 2] > .015:
                        kind = "normal"
                    else:
                        continue
                    options[kind].append(t)
                for kind, times in options.items():
                    if times:
                        t = int(rng.choice(times))
                        buckets[kind].append(dict(offset=offset, lane=i, tick=t, stratum=kind, scenario_id=scene,
                            map_id=int(d["map_id"][i]), target_track_id=int(d["track_id"][i]),
                            start_distance_m=float(d["start"][i]), speed_mps=float(obs[t, 2]*100),
                            lead_gap_m=float(lead_gap[t]), observed_road_edge_distance_m=float(edge_gap[t]),
                            nominal_collision_scene=bool((event == 1).any()), nominal_offroad_scene=bool((event == 2).any()),
                            nominal_next_5_cost=int((event[t:t+5] != 0).sum())))
    chosen = []
    used = set()
    for kind in STRATA:
        unique = [r for r in buckets[kind] if r["scenario_id"] not in used]
        for i in rng.choice(len(unique), size=min(len(unique), SAMPLES_PER_STRATUM), replace=False):
            record = unique[i]
            used.add(record["scenario_id"])
            chosen.append(record)
    if len(chosen) < 64:
        raise ValueError(f"Insufficient unique valid anchors: {len(chosen)}")
    for i, row in enumerate(chosen):
        row["state_id"] = i
        row["q_head_0"], row["q_head_1"] = map(int, rng.choice(5, 2, replace=False))
    write_csv("anchors.csv", chosen)
    return chosen, {s: len(v) for s, v in buckets.items()}


@torch.no_grad()
def observations(agent, files, anchors):
    groups = {}
    for file in files:
        with np.load(file) as d:
            groups[int(file.stem.split("-")[-1])] = dict(d)
    obs = np.concatenate([d["obs"][i, :n+1] for d in groups.values() for i, n in enumerate(d["length"])])
    encoded = torch.cat([agent.model.encode(tensor(agent, x), None) for x in np.array_split(obs, 60)])
    scale = encoded.std(0).clamp_min(.001)
    states = np.stack([groups[r["offset"]]["obs"][r["lane"], r["tick"]] for r in anchors])
    actions = np.stack([groups[r["offset"]]["action"][r["lane"], r["tick"]:r["tick"]+5] for r in anchors])
    return groups, scale, agent.model.encode(tensor(agent, states), None), actions


def jacobians(agent, z, actions):
    a = actions[:, 0]
    jac = torch.func.jacrev(lambda s, u: agent.model.next(s, u, None), argnums=(0, 1))
    state, action = torch.func.vmap(jac, chunk_size=8)(z, a)
    jac = {"dynamics_z": state, "dynamics_action": action}
    a = a.detach().requires_grad_()
    r, c = local(agent, z, a)
    vals = {"reward_head": r, "cost_head": c,
            "reward_q_ensemble_mean": math.two_hot_inv(
                agent.model.Q(z, a, None, return_type="all"), agent.cfg).mean(0)[..., 0],
            "online_cost_value": agent.cost_values(z, a)[..., 0],
            "target_cost_value": agent.cost_values(z, a, "target_cost_values")[..., 0]}
    jac.update({key: torch.autograd.grad(x.sum(), a, retain_graph=True)[0] for key, x in vals.items()})
    return {k: cpu(v).reshape(len(z), -1) for k, v in jac.items()}


@torch.no_grad()
def predictions(agent, groups, anchors, scale):
    points, stats = [], {}
    for h in HORIZONS:
        windows = [(d, i, t) for d in groups.values() for i, n in enumerate(d["length"]) for t in range(n-h+1)]
        positions = {(int(d["map_id"][i]), t): j for j, (d, i, t) in enumerate(windows)}
        results = {}
        for start in range(0, len(windows), 256):
            chunk = windows[start:start+256]
            oo = tensor(agent, np.stack([d["obs"][i,t:t+h+1] for d,i,t in chunk]))
            aa = tensor(agent, np.stack([d["action"][i,t:t+h] for d,i,t in chunk]))
            labels = {key: np.stack([d[key][i,t:t+h] for d,i,t in chunk]) for key in ("event","reward","term")}
            actual = agent.model.encode(oo, None)
            z = z0 = actual[:, 0]
            rs, cs, ts = [], [], []
            for t in range(h):
                r, c = local(agent, z, aa[:, t])
                z = agent.model.next(z, aa[:, t], None)
                rs.append(cpu(r))
                cs.append(cpu(c))
                ts.append(cpu(agent.model.termination(z, None)[..., 0]))
            dz, dp = z - actual[:, -1], z0 - actual[:, -1]
            p = np.asarray(ts).T
            values = dict(latent_nrmse=cpu(((dz/scale).square().mean(-1)).sqrt()),
                persistence_nrmse=cpu(((dp/scale).square().mean(-1)).sqrt()),
                latent_cosine=cpu(torch.nn.functional.cosine_similarity(z, actual[:, -1])),
                persistence_cosine=cpu(torch.nn.functional.cosine_similarity(z0, actual[:, -1])),
                reward_mae=np.abs(np.asarray(rs).T-labels["reward"]).mean(1),
                cost_mae=np.abs(np.asarray(cs).T-(labels["event"] != 0)).mean(1),
                predicted_termination=p[:, -1], actual_termination=labels["term"][:, -1],
                termination_brier=((p-labels["term"])**2).mean(1))
            for key, v in values.items():
                results.setdefault(key, []).append(v)
        results = {k: np.concatenate(v) for k, v in results.items()}
        y = results["actual_termination"]
        p = results["predicted_termination"]
        summary = {k: float(v.mean()) for k,v in results.items() if k not in ("actual_termination","predicted_termination")}
        ap, auc = binary_ranking(y, p)
        summary.update(n=len(y), latent_ratio=summary["latent_nrmse"]/summary["persistence_nrmse"],
                       positive=int(y.sum()), termination_accuracy=float(((p>.5)==y).mean()),
                       termination_recall=float((p[y]>.5).mean()), termination_fpr=float((p[~y]>.5).mean()),
                       termination_roc_auc=auc, termination_pr_auc=ap)
        stats[h] = summary
        for row in anchors:
            idx = positions[row["map_id"], row["tick"]]
            points.append(dict(**row, horizon=h, **{k:v[idx].item() for k,v in results.items()}))
    return points, stats


def actor_gradients(agent, z, pairs, anchor_rows):
    named = list(agent.model._pi.named_parameters())
    params = tuple(p.requires_grad_(True) for _, p in named)
    lam = agent.model.lagrange_multiplier
    mu = agent.model.penalty_multiplier
    limit = agent.model.cost_limit
    rows = []
    gates = []
    state_rows = []
    try:
        for h in HORIZONS:
            value, alive = objective(agent, z, h, pairs)
            g = value[:, 1].mean() - limit
            psi, _, _ = lagrangian(g, lam, mu)
            # Minimize -J_R plus the original augmented-Lagrangian penalty.
            objectives = dict(reward=value[:,0].mean(), cost=value[:,1].mean(),
                              constrained_loss=-value[:,0].mean() + psi)
            gates.append(dict(horizon=h, predicted_return=float(value[:,0].mean().detach()),
                              predicted_cost=float(value[:,1].mean().detach()), constraint=float(g.detach()),
                              eta=float((lam+mu*g).detach()), active=bool((lam+mu*g).detach()>0),
                              imagined_terminated=int((~alive[:, -1]).sum()), psi=float(psi.detach())))
            for key, val in objectives.items():
                grads = torch.autograd.grad(val, params, retain_graph=True)
                v = torch.cat([t.flatten() for t in grads]).detach()
                norm = float(v.norm())
                n = max(1,len(v)//100)
                for (name, _), grad in zip(named, grads):
                    flat = cpu(grad).ravel()
                    rows.append(dict(horizon=h, objective=key, layer=name, parameters=len(flat), norm=float(grad.norm()),
                        absolute_median=float(np.median(abs(flat))), absolute_p95=float(np.percentile(abs(flat),95)),
                        absolute_max=float(abs(flat).max()), exact_zero_fraction=float((flat==0).mean()),
                        finite_fraction=float(np.isfinite(flat).mean()), total_norm=norm,
                        total_top1pct_squared_gradient_share=float(v.abs().topk(n).values.square().sum()/v.square().sum().clamp_min(1e-30))))
            eta = (lam + mu*g).detach().clamp_min(0.)
            per_state = dict(reward=value[:,0], cost=value[:,1],
                             constrained_loss=-value[:,0]+eta*value[:,1])
            for key, val in per_state.items():
                for i, single in enumerate(val):
                    grads = torch.autograd.grad(single, params, retain_graph=True)
                    sq = torch.stack([t.square().sum() for t in grads]).sum()
                    state_rows.append(dict(state_id=i, scenario_id=anchor_rows[i]["scenario_id"], horizon=h,
                                           objective=key, norm=float(sq.sqrt())))
        assert all(p.grad is None for p in agent.model.parameters())
    finally:
        agent.model._pi.requires_grad_(False)
    return rows, gates, state_rows


def differentiate():
    agent, layout = model()
    files = sorted(RAW.glob("validation-*.npz"))
    if len(files) != 16:
        raise RuntimeError(f"Expected sixteen native validation replays, found {len(files)}")
    anchors, pools = choose(layout, files)
    groups, scale, z, base = observations(agent, files, anchors)
    pairs = tensor(agent, np.asarray([[r["q_head_0"],r["q_head_1"]] for r in anchors]))
    actions = tensor(agent, base)
    jac = jacobians(agent,z,actions)
    point_rows, prediction = predictions(agent,groups,anchors,scale)
    actor, gate, actor_states = actor_gradients(agent,z,pairs,anchors)
    rng = np.random.default_rng(SAMPLE_SEED + 1)
    gradient_rows, direction_rows, alignment = [], [], []
    perturbations = {}
    by_horizon = {}
    base_predictions = []
    for h in HORIZONS:
        a = actions[:, :h].detach().requires_grad_()
        v, m = objective(agent, z, h, pairs, a)
        base_predictions.append(cpu(v))
        g = [cpu(torch.autograd.grad(v[:,i].sum(), a, retain_graph=True)[0]) for i in range(4)]
        gr, gc = g[:2]
        by_horizon[h] = g
        for i,r in enumerate(anchors):
            for k,x in zip(("reward","cost","prefix_reward","prefix_cost"),g):
                for t in range(h):
                    vnorm = float(np.linalg.norm(x[i,t]))
                    gradient_rows.append(dict(**r,horizon=h,objective=k,action_step=t,
                        longitudinal=float(x[i,t,0]),steering=float(x[i,t,1]),l2=vnorm,
                        sequence_l2=float(np.linalg.norm(x[i])),finite=bool(np.isfinite(x[i,t]).all()),
                        effectively_zero=vnorm<1e-10,imagined_termination=bool(not m[i,-1].item()),
                        base_boundary_fraction=float((np.abs(base[i,:h]) >= 1-1e-6).mean())))
        directions = [gr,-gc,*[rng.normal(size=gr.shape).astype(np.float32) for _ in range(2)]]
        for delta in DELTAS:
            for key,direction in zip(DIRECTIONS,directions):
                nominal_norm = np.linalg.norm(direction.reshape(len(z),-1), axis=1)
                normalized = direction/np.maximum(nominal_norm[:,None,None],1e-12)
                offsets = delta*normalized
                raw = np.stack((base[:,:h]+offsets,base[:,:h]-offsets))
                clipped = np.clip(raw,-1.,1.)
                perturbations[h,delta,key] = clipped
                with torch.no_grad():
                    vm, masks = zip(*(objective(agent,z,h,pairs,tensor(agent,branch)) for branch in clipped))
                values = cpu(torch.stack(vm))
                signs = cpu(torch.stack(masks))
                da = clipped[0]-clipped[1]
                sym = clipped[0]+clipped[1]-2*base[:,:h]
                for i,r in enumerate(anchors):
                    row = dict(**r,horizon=h,delta=delta,direction=key,gradient_direction_l2=float(nominal_norm[i]),
                               clipped_plus_fraction=float(np.mean(raw[0,i]!=clipped[0,i])),
                               clipped_minus_fraction=float(np.mean(raw[1,i]!=clipped[1,i])),
                               realized_delta_l2=float(np.linalg.norm(da[i])),
                               effective_step_ratio=float(np.linalg.norm(da[i])/(2*delta)),
                               midpoint_shift_l2=float(np.linalg.norm(sym[i]/2)),
                               realized_projected_fraction=float((da[i]*normalized[i]).sum()/(2*delta)),
                               plus_model_gate_cut=bool(not signs[0,i,-1]),minus_model_gate_cut=bool(not signs[1,i,-1]),
                               model_gate_changed=bool((signs[0,i]!=signs[1,i]).any()),
                               realized_longitudinal_l2=float(np.linalg.norm(da[i,:,0])),
                               realized_steering_l2=float(np.linalg.norm(da[i,:,1])))
                    for j, name in enumerate(("reward","cost","prefix_reward","prefix_cost","terminal_reward","terminal_cost")):
                        row[f"model_plus_{name}"] = float(values[0,i,j])
                        row[f"model_minus_{name}"] = float(values[1,i,j])
                        row[f"model_delta_{name}"] = float(values[0,i,j]-values[1,i,j])
                    for j,name in enumerate(("reward","cost","prefix_reward","prefix_cost")):
                        row[f"linear_delta_{name}"] = float((g[j][i]*da[i]).sum())
                    direction_rows.append(row)
    for i,r in enumerate(anchors):
        for a,b in ((1,3),(1,5),(3,5)):
            for j, name in enumerate(("reward","cost","prefix_reward","prefix_cost")):
                u,v = by_horizon[a][j][i,0],by_horizon[b][j][i,0]
                norm = np.linalg.norm(u)*np.linalg.norm(v)
                alignment.append(dict(state_id=i,scenario_id=r["scenario_id"],objective=name,horizon_a=a,horizon_b=b,
                                      first_action_cosine=float(u@v/norm) if norm>1e-20 else None))
    summary = dict(checkpoint=str(OUT.parent/"checkpoints/final.pt"), anchors=len(anchors), pools=pools,
                   predictions=prediction, actor_gate=gate,
                   actor_state_norms=[dict(horizon=h,objective=o,**quant([s["norm"] for s in actor_states
                       if s["horizon"]==h and s["objective"]==o])) for h in HORIZONS for o in ("reward","cost","constrained_loss")],
                   lagrange_multiplier=float(agent.model.lagrange_multiplier), penalty_multiplier=float(agent.model.penalty_multiplier),
                   exact_config_cost_limit=float(agent.safe["cost_limit"]), model_cost_limit=float(agent.model.cost_limit),
                   variance_floor=.001, replay_scenes=sum(len(d["map_id"]) for d in groups.values()),
                   historical_mismatches=int(sum(d["historical_mismatches"] for d in groups.values())),
                   jacobians={k:dict(**quant(np.linalg.norm(v,axis=1)),zero_element_fraction=float((v==0).mean()),
                                   scalar_elements=int(v.size),l2_shape=list(v.shape)) for k,v in jac.items()},
                   prediction_window_scope="all valid in-episode windows; final state at H, head errors over all H steps")
    (OUT/"model_summary.json").write_text(json.dumps(summary, indent=2))
    np.savez_compressed(RAW/"actions.npz", actions=base, model_baselines=np.asarray(base_predictions),
                         variants=np.stack([np.pad(perturbations[k], ((0,0),(0,0),(0,5-k[0]),(0,0)))
                                            for k in CASES], axis=1))
    for name,rows in (("gradient_metrics.csv",gradient_rows),("actor_gradient.csv",actor),
                      ("actor_gradient_by_state.csv",actor_states),("prediction_error.csv",point_rows),
                      ("predicted_directions.csv",direction_rows),("gradient_alignment.csv",alignment)):
        write_csv(name,rows)
    print(f"Frozen gradients, finite differences and forward predictions ready for {len(anchors)} anchors.",flush=True)


if __name__ == "__main__":
    differentiate()
