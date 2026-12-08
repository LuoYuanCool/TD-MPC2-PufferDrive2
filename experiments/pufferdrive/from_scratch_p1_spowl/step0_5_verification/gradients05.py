"""Exact B/C time and channel gradient ledger, with scene-level growth CIs."""
import numpy as np
import torch

from io05 import PROTOCOL, STEP0, dump, seed_one
from assets import frozen_partner, physical_model
from objective05 import Objective

CHANNELS = ("reward_or_terminal_q", "geo", "al_window_or_cost_tail", "entropy")


def vector(loss, params, retain=True):
    return torch.cat([v.reshape(-1) for v in torch.autograd.grad(loss, params, retain_graph=retain)])


def get_input(raw, rows, device):
    names = ("start_obs", "history", "has", "previous", "has_previous")
    batch = tuple(torch.as_tensor(raw[k][rows], device=device) for k in names)
    # This first-lifecycle proxy is restricted to the legacy diagnostic anchors.
    # It reproduces Step 0's treatment and is never written to a training Replay.
    return (*batch, batch[0][:, 6] < 0.5)


def ledger(vectors):
    x = vectors.double()
    summed = x.sum(0)
    norms = x.norm(dim=-1)
    norm = summed.norm()
    gram = x @ x.T
    sq = gram.trace()
    dots = 2 * gram.triu(1).sum()
    return dict(step_norm=norms.tolist(), norm_sum=float(norms.sum()), sum_norm=float(norm),
                coherence=float(norm / (norms.sum() + 1e-12)), diagonal=float(sq),
                cross_products=float(dots), squared_error=float((norm.square() - sq - dots).abs()))


def fit_growth(values):
    t = np.arange(values.shape[-1])
    slope = (np.log(np.maximum(values, 1e-12)) * (t - t.mean())).sum(-1) / np.square(t - t.mean()).sum()
    return np.exp(slope)


def growth(values, rng):
    boot = []
    for _ in range(100):
        draw = values[rng.integers(len(values), size=(200, len(values)))]
        boot.extend(fit_growth(np.quantile(draw, .95, axis=1)))
    return dict(N_scenes=len(values), p95=np.quantile(values, .95, axis=0).tolist(),
                factor=float(fit_growth(np.quantile(values, .95, axis=0))),
                ci95=np.quantile(boot, [.025, .975]).tolist())


def compare(b, c):
    total_b, total_c = b.sum((0, 1)).double(), c.sum((0, 1)).double()
    delta = total_c - total_b
    d2 = delta.square().sum()
    cross = 2 * total_b.dot(delta)
    return dict(B_total=float(total_b.norm()), C_total=float(total_c.norm()),
                temporal=float(delta.norm()), temporal_squared=float(d2),
                B_and_temporal_cross=float(cross),
                C_squared_identity_error=float((total_c.square().sum() - total_b.square().sum() - d2 - cross).abs()),
                per_step_c_over_b=(c.sum(1).norm(dim=-1) / (b.sum(1).norm(dim=-1) + 1e-12)).tolist())


def batch_run(agent, obj, raw, eps, rows, horizon):
    params = tuple(agent.model._pi.parameters())
    scale = agent.scale.value.detach().clone().squeeze()
    batch = get_input(raw, rows, agent.device)
    c, cb, cm, ca = obj.terms(*batch, horizon, eps[:horizon+1], False)
    b, bb, bm, ba = obj.terms(*batch, horizon, eps[:horizon+1], True)
    forward = max(float((x.detach() - y.detach()).abs().max()) for x, y in ((b,c),(bb,cb),(ba,ca)))
    assert torch.equal(cm, bm) and forward < 1e-6
    direct_c, lc, kappa = obj.loss(c, scale)
    direct_b, lb, _ = obj.loss(b, scale, kappa=kappa)
    diagnostics = {}
    matrices = []
    for arm, channels, direct in (("B", lb, direct_b), ("C", lc, direct_c)):
        actual = vector(direct, params)
        grads = torch.stack([vector(v, params) for v in channels.flatten()]).view(horizon+1, 4, -1)
        error = float((actual - grads.sum((0,1))).abs().max())
        assert error < PROTOCOL["gradient_reconstruction_max"] and torch.isfinite(grads).all()
        window = grads[:-1].sum(1)
        channel = {name: ledger(grads[:-1,k]) for k,name in enumerate(CHANNELS)}
        diagnostics[arm] = dict(channel=channel, window=ledger(window),
                                terminal_channel_norm=grads[-1].norm(dim=-1).tolist(),
                                terminal=float(grads[-1].sum(0).norm()),
                                whole=ledger(grads.sum(1)),
                                direct_norm=float(actual.norm()), reconstruction_max_abs=error)
        matrices.append(grads)
    diagnostics.update(compare(*matrices), forward_max_abs=forward, kappa=float(kappa))
    for k,name in enumerate(CHANNELS):
        b, c = (g[:-1,k].norm(dim=-1) for g in matrices)
        diagnostics["B"][name + "_C_over_B"] = (c / (b + 1e-12)).tolist()
    return diagnostics


def main():
    agent = seed_one(5)
    obj = Objective(agent, frozen_partner(agent.device), physical_model(agent.device))
    with np.load(STEP0 / "check01_replay_anchors.npz") as stored:
        raw = {k:stored[k] for k in stored.files}
    if "start_obs" not in raw:
        raw["start_obs"] = raw["obs"][:,0]
    ids = raw["scenario_id"]
    assert len(ids) == 8192
    gen = torch.Generator(device=agent.device).manual_seed(PROTOCOL["gradient_noise_seed"])
    records = []
    for k in range(32):
        rows = np.arange(256*k, 256*(k+1))
        eps = torch.randn((6, 256, 2), generator=gen, device=agent.device)
        records.append({str(h):batch_run(agent,obj,raw,eps,rows,h) for h in (1,3,5)})
        if (k+1) % 4 == 0:
            print(f"exact gradient batches {k+1}/32", flush=True)
            dump("gradient_batches_progress.json", records)

    rng = np.random.default_rng(PROTOCOL["scene_growth_sample_seed"])
    _, first = np.unique(ids, return_index=True)
    selected = np.sort(rng.choice(first, PROTOCOL["scene_growth_sample_size"], replace=False))
    params = tuple(agent.model._pi.parameters())
    scale = agent.scale.value.detach().clone().squeeze()
    scene_rows = []
    for k,row in enumerate(selected):
        eps = torch.randn((6, 1, 2), generator=gen, device=agent.device)
        inputs = get_input(raw, [row], agent.device)
        item = {"scenario":str(ids[row]), "row":int(row)}
        for arm, detached in (("B", True), ("C", False)):
            terms, *_ = obj.terms(*inputs,5,eps,detached)
            _, channels, _ = obj.loss(terms, scale)
            item[arm] = [float(vector(v,params).norm()) for v in channels[:-1].sum(-1)]
        scene_rows.append(item)
        if (k+1) % 24 == 0:
            print(f"scene gradient anchors {k+1}/{len(selected)}", flush=True)
    factors = {str(h):{arm:growth(np.array([s[arm][:h] for s in scene_rows]),rng)
                        for arm in ("B","C")} for h in (3,5)}
    ratios = {}
    for arm in ("B","C"):
        p95 = [np.quantile([r[str(h)][arm]["direct_norm"] for r in records],.95) for h in (1,3,5)]
        ratios[arm] = dict(p95=p95, H5_over_H1=p95[-1]/p95[0])
    contributions = []
    for row in records:
        first = row["1"]["B"]["window"]
        last = row["5"]["B"]["window"]
        c_last = row["5"]["C"]["window"]
        contributions.append(dict(
            window_mass_growth=last["norm_sum"] / (first["norm_sum"] + 1e-12),
            window_B_coherence=last["coherence"],
            window_BPTT_gain=c_last["sum_norm"] / (last["sum_norm"] + 1e-12),
            with_terminal_C_H5_over_H1=row["5"]["C_total"] / (row["1"]["C_total"] + 1e-12),
            terminal_and_entropy_included_in_direct=True))
    assert not any(p.grad is not None for p in agent.model.parameters())
    dump("gradients.json", dict(legacy_original_init_saved=False, new_master_seed=1, batches=records,
                                N_scenes=int(len(np.unique(ids))),
                                ratios=ratios, growth=factors, scene_rows=scene_rows,
                                contributions=contributions, optimizer_steps=0))


if __name__ == "__main__":
    main()
