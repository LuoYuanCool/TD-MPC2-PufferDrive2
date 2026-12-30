"""Frozen H=3 diagnostics on matched training-pool trajectories, never on test data."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from model11 import B_P, History, VehicleEnv, cv12_model, load_model, predict
from all_agents_env import DDR_PARAMS_PATH
from C_v11.imagination import integrate
from C_v11.readout import load_for_eval
from common import math as tdmath
from common_sp import EVAL_SEED, atomic_write_text
from eval11 import scenarios


@torch.no_grad()
def collect(ag, gru):
    # A common policy-free probe: same uniform actions as warm-up, fixed seed.
    map_dir, rows = scenarios('dev')
    ids = [int(r['map_id']) for r in rows[:64]]
    env = VehicleEnv(map_dir, len(ids), EVAL_SEED, 1, map_ids=ids, evaluation=True,
                     condition_mode='default', route='Global')
    try:
        active = env.active_mask.astype(bool)
        live = active.copy()
        history = History(env) if gru else None
        params = json.loads(DDR_PARAMS_PATH.read_text())
        d = env.init_distances[active] - env.cfg['goal_radius']
        amp = params['goal_weight'] * np.clip(d / params['goal_ramp_m'], 0, 1)
        shape = (env.max_steps, int(active.sum()))
        rng = np.random.default_rng(EVAL_SEED)
        tape = rng.uniform(-1, 1, (*shape, 2)).astype(np.float32)
        z = torch.zeros((*shape, 544), device=ag.device)
        labels = np.zeros((*shape, 3), np.float32)
        valid = np.zeros(shape, bool)
        digest = hashlib.sha256(tape.tobytes())
        a = np.zeros((*active.shape, 2), np.float32)
        for t, sample in enumerate(tape):
            if not live.any():
                break
            valid[t] = live[active]
            digest.update(env.obs_all[live].tobytes())
            x = history.pack(env) if gru else env.actor_observations()
            z[t, valid[t]] = ag.model.encode(torch.as_tensor(x[live], device=ag.device), None)
            a[active] = sample
            step = env.step_all_agents(a, live.any(axis=1))
            if gru:
                history.advance(a, step)
            hit = step['events'] > 0
            drive = step['rewards_ddr'] - step['reward_terms']['goal']
            labels[t] = np.stack((drive, hit, step['reached'] & ~hit), -1)[active]
            live &= ~(hit | step['terminated'] | step['truncated'])
        assert not live.any()
        meta = dict(maps=ids, vehicles=shape[1], frames=int(valid.sum()),
                    seed=EVAL_SEED, behavior='uniform [-1,1]', trace_sha256=digest.hexdigest())
        return meta, z, *(torch.as_tensor(x, device=ag.device) for x in (tape, labels, valid, amp))
    finally:
        env.close()


@torch.no_grad()
def forecast(ag, read, awm, z, tape, labels, valid):
    # Use the same outgoing action and target frame for 0, 1, 2 and 3 steps of prediction.
    i, v = valid[3:].nonzero(as_tuple=True)
    t = i + 3
    truth = z[t, v]
    drive, hit, goal = labels[t, v].unbind(1)
    metrics = []
    for k in range(4):
        start = state = z[t-k, v]
        prefix = []
        for j in range(k):
            prefix.append(tape[t-k+j, v])
            state = predict(ag, start, prefix) if awm else ag.model.next(state, prefix[-1], None)
        r, p = read(state, tape[t, v])
        risk = p[:, 2:].sum(1)
        metrics.append(dict(depth=k, frames=len(v), incidents=int(hit.sum()), safe_arrivals=int(goal.sum()),
            physical_mse=float((state[:, :512]-truth[:, :512]).square().mean()),
            persistence_mse=float((start[:, :512]-truth[:, :512]).square().mean()),
            drive_rmse=float((r[:, 0]-drive).square().mean().sqrt()),
            incident_brier=float((risk-hit).square().mean()),
            safe_arrival_brier=float((p[:, 1]-goal).square().mean()),
            incident_probability_on_hits=float(risk[hit.bool()].mean()) if hit.any() else None))
    return metrics


def response(ag, read, awm, z0, a0, amp, cut):
    # Deterministic mean feedback and ensemble-average tail. Only lagged explicit
    # AWM inputs are detached. The feedback path z1 -> pi(z1) -> z2 stays live.
    z, a = z0, a0
    prefix, states, steps = [], [], []
    for _ in range(3):
        r, p = read(z, a)
        prefix.append(a)
        z = predict(ag, z0, prefix) if awm else ag.model.next(z, a, None)
        if cut:
            prefix[-1] = a.detach()
        states.append(z)
        steps.append((r, p, ag.before_deadline(z)))
        a = ag.model._pi(z)[:, :2].tanh()

    def tail():
        logits = ag.model.Q(z, a, None, return_type='all', detach=True)
        q = tdmath.two_hot_inv(logits, ag.cfg).mean(0)
        task = cv12_model.task_scores(ag, z, a)[0]
        risk = cv12_model.safety_members(ag, z, a, detach=True)[0].mean(0)
        return q, task, risk

    alive = ag.before_deadline(z0)
    jd, jt, jp = integrate(steps, alive, alive, tail)
    return states, jd+amp*jt, jp


def compare(full, cut):
    x, y = full.flatten(), cut.flatten()
    norm = x.norm() * y.norm()
    return dict(full=float(x.norm()), cut=float(y.norm()), direct_delta=float((x-y).norm()),
                cosine=float((x@y)/norm) if norm > 0 else None)


def probe(ag, read, awm, lam, z, valid, amp):
    # Keep three action ticks and an unexpired tail. No filtering on future events.
    t, v = valid[:-3].nonzero(as_tuple=True)
    i = np.random.default_rng(EVAL_SEED).choice(len(v), 1024, replace=False)
    start, amplitude = z[t[i], v[i]], amp[v[i], None]
    a0 = ag.model._pi(start)[:, :2].tanh()
    states, reward, risk = response(ag, read, awm, start, a0, amplitude, False)
    out = dict(n=len(i), lambda_eff=lam, sensitivity={})
    for col, name in enumerate(('accel', 'steer')):
        with torch.no_grad():
            delta = torch.zeros_like(a0)
            delta[:, col] = .05
            minus, plus = (a0-delta).clamp(-1, 1), (a0+delta).clamp(-1, 1)
            _, r0, p0 = response(ag, read, awm, start, minus, amplitude, False)
            _, r1, p1 = response(ag, read, awm, start, plus, amplitude, False)
            span = (plus-minus)[:, col:col+1]
            out['sensitivity'][name] = dict(mean_span=float(span.mean()),
                mean_abs_reward_slope=float(((r1-r0)/span).abs().mean()),
                mean_abs_risk_slope=float(((p1-p0)/span).abs().mean()),
                mean_abs_reward_change=float((r1-r0).abs().mean()),
                mean_abs_risk_change=float((p1-p0).abs().mean()))
    if awm:
        alt, r, p = response(ag, read, awm, start, a0, amplitude, True)
        assert all(torch.equal(x, y) for x, y in zip(states+[reward, risk], alt+[r, p]))
        out['same_forward'] = True
        def gradients(y):
            first, *actor = torch.autograd.grad(y.sum(), (a0, *ag.model._pi.parameters()), retain_graph=True)
            return first, torch.nn.utils.parameters_to_vector(actor)/len(i)
        for label, full, cut in [('reward', reward, r), ('risk', risk, p),
                ('scaled_return_minus_risk', ag.scale(reward)-lam*risk/B_P, ag.scale(r)-lam*p/B_P)]:
            gf, af = gradients(full)
            gc, ac = gradients(cut)
            out[label] = dict(first_action=compare(gf, gc), actor=compare(af, ac))
    return out


if __name__ == '__main__':
    # The native PufferDrive import changes the working directory.
    path = Path(__file__).resolve().parent / sys.argv[1]
    agent, saved = load_model(path)
    agent.model.eval()
    read = load_for_eval(saved['readout'], agent.device)
    spec = saved['spec']
    meta, z, tape, labels, valid, amp = collect(agent, spec['gru'])
    meta.update(step=saved['gradient_updates'], gru=spec['gru'], awm=spec['awm'],
        forecast=forecast(agent, read, spec['awm'], z, tape, labels, valid),
        probe=probe(agent, read, spec['awm'], saved['pid_readings']['lambda_eff'], z, valid, amp))
    out = path.parents[1]/'eval'/str(meta['step'])/'diag.json'
    atomic_write_text(out, json.dumps(meta, indent=2, allow_nan=False)+'\n')
    print(out, meta['frames'], 'diagnostic frames')
