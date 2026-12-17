"""Frozen CPU counterfactual for the V12 Actor. No optimizer or training RNG.

Reproduce the masks and recurrences in C_v11.imagination.Learner.objectives.
The B path detaches successors, not readouts, event weights or later actions.
Each batch has one sampled a0 and one noise tape for both objectives. A "first
action" is the first imagined action at each valid Actor start in the batch.
"""
import math
import numpy as np
import torch

from network import math as td_math, task_scores, safety_members

SEED = 1213
N_BATCHES = 3
EPS = 1e-8  # threshold on a single action's unaveraged two-vector


def _window_indices(replay, spans):
    """Sample within the fixed complete-life sample. Return absolute row IDs."""
    rng = np.random.default_rng(SEED)
    starts, lengths = np.asarray(spans, dtype=np.int64).T
    end = starts + lengths
    now = replay["total_rows"]
    assert (starts >= now - replay["capacity"]).all() and (end <= now).all()
    draws = []
    for rows in (replay["capacity"], replay["recent_rows"]):
        left = np.maximum(starts, now - rows)
        eligible = np.flatnonzero(end - left > 3)
        ids = rng.choice(eligible, (N_BATCHES, 128), replace=True)
        draws.append(left[ids] + rng.integers(end[ids] - left[ids] - 3))
    return np.hstack(draws)[:, None, :] + np.arange(4)[None, :, None]


@torch.no_grad()
def _starts(ag, replay, absolute, local):
    f = replay["fields"]
    ix = torch.as_tensor(absolute % replay["capacity"])
    assert (f["episode"][ix] == f["episode"][ix[:1]]).all()
    done = f["terminated"][ix[1:]].bool() | f["time_limit"][ix[1:]].bool()
    assert not done[:-1].any()
    valid = torch.cat([torch.ones_like(done[:1]), done.cumsum(0) == 0])
    clean = f["clean"][ix].bool()
    assert torch.equal(clean[1:], clean[:-1] & (f["native_event"][ix[1:]] == 0))
    m = f["m_i"][ix[:1]].expand_as(valid).float()
    assert (f["m_i"][ix] == m).all()
    obs = torch.cat([f[k][ix] for k in ("obs", "condition", "task_clock")], -1)
    if local:
        # V10-I/R uses the detached world-model rollout along *logged* actions.
        zs = [ag.model.encode(obs[0], None)]
        for a in f["action"][ix[1:]].unbind():
            zs.append(ag.model.next(zs[-1], a, None))
        z = torch.cat(zs)
    else:
        z = ag.model.encode(obs.flatten(0, 1), None)
    assert ag.before_deadline(z)[valid.flatten()].all()
    z = torch.where(valid.reshape(-1, 1), z, 0.)
    return z.detach(), valid, clean, m, int(f["episode"][ix[0]].unique().numel())


def _path(ag, read, z, a, tape, valid, clean, full, *, risk=True, reward=True):
    u = (valid.reshape(-1, 1) & ag.before_deadline(z)).float()
    w = u * clean.reshape(-1, 1)
    jd = jt = jp = torch.zeros_like(w)
    for h, eps in enumerate(tape):
        r, events = read(z, a)
        pn, pg, pc, pb = events.split(1, -1)
        jd = jd + .95 ** h * u * r
        jt = jt + .99 ** h * w * pg
        jp = jp + w * (pc + pb)
        z = ag.model.next(z, a, None)
        if not full:
            z = z.detach()
        alive = ag.before_deadline(z)
        u = u * (pn + pc) * alive
        w = w * pn * alive
        z = torch.where(alive, z, 0.)
        mu, raw = ag.model._pi(z).chunk(2, -1)
        log_sd = td_math.log_std(raw, ag.model.log_std_min, ag.model.log_std_dif)
        a = (mu + eps * log_sd.exp()).tanh()
    if reward or (risk and tape):
        sg, _, prob = task_scores(ag, z, a)
    if reward:
        q = ag.model.Q(z, a, None, return_type="avg", detach=True)
        jd = jd + .95 ** len(tape) * u * q
        jt = jt + .99 ** len(tape) * w * sg
    delta = None
    if risk:
        p = safety_members(ag, z, a, detach=True)[0].mean(0)
        jp = jp + w * p
        if tape:
            # Keep w3 on the graph, including for B. Only the risk tail changes.
            delta = w * (prob[..., 90:92].sum(-1, keepdim=True) - p)
    return jd, jt, jp, w, delta


def _angle(g, h):
    # The zero-multiplier control should give exactly 0 degrees for a nonzero
    # total gradient. Float32 dot products can otherwise give a small angle.
    if torch.equal(g, h):
        return 0. if g.norm() else None
    g, h = g.double(), h.double()
    n = g.norm() * h.norm()
    if not n:
        return None
    return math.degrees(math.acos(float(((g @ h) / n).clamp(-1, 1))))


def _change(row, name, g, d):
    new = g + d
    row[name + "_norm"] = float(g.norm())
    row[name + "_new_norm"] = float(new.norm())
    row[name + "_delta_norm"] = float(d.norm())
    row[name + "_relative"] = float(d.norm() / g.norm()) if g.norm() else None
    row[name + "_angle"] = _angle(g, new)
    row[name + "_delta_angle"] = _angle(g, d)


def _pairs(row, name, a, b):
    norms = a.norm(dim=1), b.norm(dim=1)
    ok = (norms[0] > EPS) & (norms[1] > EPS)
    ct = (a * b).sum(1)[ok] / (norms[0] * norms[1])[ok]
    row[name + "_defined"] = int(ok.sum())
    row[name + "_opposite"] = int((ct < 0).sum())
    row[name + "_median_deg"] = float(torch.rad2deg(ct.clamp(-1, 1).acos()).quantile(.5)) if len(ct) else None


def _batch(ag, read, saved, absolute, num):
    cfg, spec = ag.cfg, saved["spec"]
    h = spec["imagine_h"]
    assert h in (0, 3) and (h == 0) == (read is None)
    z, valid, clean, amplitude, n_lives = _starts(ag, saved["replay"], absolute, h == 0)
    a0, info = ag.model.pi(z, None)
    tape = [torch.randn_like(a0) for _ in range(h)]
    fr, fp = spec["reward_bptt"], spec["risk_bptt"]
    jd, jt, jp, w, delta = _path(ag, read, z, a0, tape, valid, clean, fr, risk=fr == fp)
    if fr != fp:
        _, _, jp, wp, delta = _path(ag, read, z, a0, tape, valid, clean, fp, reward=False)
        torch.testing.assert_close(wp, w, atol=1e-6, rtol=1e-6)
        w = wp
    n_valid = int(valid.sum())
    keep = (valid & clean).flatten()
    n_clean = int(keep.sum())
    rho = cfg.rho ** torch.arange(valid.shape[0])
    count = valid.sum(1).clamp_min(1)
    weight = (rho / len(rho) / count)[:, None].expand_as(valid)

    def reward_mean(v):
        return torch.where(valid, v.reshape_as(valid) * weight, 0.).sum()

    def risk_mean(v):
        return torch.where(valid, v.reshape_as(valid), 0.).sum() / n_valid

    reward = reward_mean(ag.scale(jd + amplitude.reshape(-1, 1) * jt))
    entropy = cfg.entropy_coef * reward_mean(info["scaled_entropy"])
    p_old = risk_mean(jp)
    lam = saved.get("pid_readings", {}).get("lambda_eff")
    bp = saved.get("calibration", {}).get("b_P")
    coef = lam / ((1 + lam) * bp) if lam is not None and bp else None
    if saved["gradient_updates"] <= 100_000:
        assert lam in (0., None)
    params = tuple(ag.model._pi.parameters())

    def grads(value):
        g = torch.autograd.grad(value, (a0, *params), retain_graph=True)
        return g[0].flatten(), torch.cat([x.flatten() for x in g[1:]])

    gr, ge, gp = grads(reward), grads(entropy), grads(p_old)
    meta = dict(batch=num, windows=valid.shape[1], lives=n_lives, valid=n_valid, clean=n_clean,
                h=h, reward_full=fr, risk_full=fp, lambda_eff=lam, b_P=bp, coef=coef,
                p_old=p_old.item(), reward_scaled=reward.item(), entropy=entropy.item(),
                action_eps=EPS, running_scale=float(saved["scale"]["value"]))
    if h:
        diff = risk_mean(delta)
        gd = grads(diff)
        meta.update(w3=risk_mean(w).item(), w3_clean=w[keep].mean().item(), tail_n=int((w > 0).sum()),
                    delta_JP=diff.item(), delta_loss=coef * diff.item() if coef is not None else None)
        if coef is not None:
            # Check scalar and parameter signs against a direct loss difference.
            d = saved["pid_readings"]["d_k"]
            def loss(p):
                return (-reward - entropy + lam * (risk_mean(p) / bp - d)) / (1. + lam)
            direct = grads(loss(jp + delta) - loss(jp))
            for g, measured in zip(gd, direct):
                torch.testing.assert_close(g * coef, measured, rtol=2e-4, atol=1e-6)
            meta["delta_check_max_abs"] = max(float((g * coef - t).abs().max()) for g, t in zip(gd, direct))
    rows = []
    for i, space in enumerate(("action", "actor")):
        r, e, p = gr[i], ge[i], gp[i]
        assert all(torch.isfinite(x).all() for x in (r, e, p))
        row = dict(meta, space=space, reward_norm=float(r.norm()), risk_norm=float(p.norm()),
                   reward_vs_minus_risk=_angle(r, -p), with_entropy_vs_minus_risk=_angle(r + e, -p))
        if i == 0:
            # Remove positive reduction weights before applying per-action thresholds.
            rv = r.reshape(-1, 2)[keep] / weight.reshape(-1, 1)[keep]
            pv = p.reshape(-1, 2)[keep] * n_valid
            _pairs(row, "reward_vs_minus_risk", rv, -pv)
        if h:
            change = gd[i]
            assert torch.isfinite(change).all()
            _change(row, "risk", p, change)
            row["reward_vs_minus_new_risk"] = _angle(r, -(p + change))
            if coef is not None:
                _change(row, "weighted", coef * p, coef * change)
                _change(row, "loss", -(r + e) / (1 + lam) + coef * p, coef * change)
                if lam == 0:
                    assert row["weighted_delta_norm"] == row["loss_delta_norm"] == 0.
            if i == 0:
                alt = pv + change.reshape(-1, 2)[keep] * n_valid
                _pairs(row, "old_vs_new", pv, alt)
                _pairs(row, "reward_vs_minus_new_risk", rv, -alt)
        rows.append(row)
    return rows


def run(ag, read, saved, spans):
    """Return small per-batch tables only. R supplies the local conflict control."""
    actor = ag.model._pi
    assert not actor.training and not any(p.requires_grad for p in actor.parameters())
    rows = []
    with torch.random.fork_rng(devices=[]), torch.enable_grad():
        torch.random.default_generator.manual_seed(SEED)
        actor.requires_grad_(True)
        try:
            for i, ix in enumerate(_window_indices(saved["replay"], spans), 1):
                rows.extend(_batch(ag, read, saved, ix, i))
        finally:
            actor.requires_grad_(False)
    return rows
