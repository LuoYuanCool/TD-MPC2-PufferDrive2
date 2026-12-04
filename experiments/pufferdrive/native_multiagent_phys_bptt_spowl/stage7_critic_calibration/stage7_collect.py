"""Stage 7 four-source collection with actual native observations at episode boundaries."""
import argparse
from collections import Counter
from time import monotonic

import numpy as np
import torch

from replay_h5 import OUT, load_models
from planner import Transition, install
from replay4 import history_np
from spowl_agent import DenseBatch
from terminal_audit import mean
from stage7_split import freeze
from archive61 import read, write

GAMMA = np.array([.95, .997])
SOURCES = ('det', 'random', 'P0', 'P1')
BLOCK = 16
SEED = 20261204


def open_batch(agent, rows, seed, network):
    cfg = agent.cfg
    env = DenseBatch(cfg.drive_map_dir, len(rows), seed, cfg.drive_workers,
                     map_ids=[r['map_id'] for r in rows], network=network, evaluation=True)
    assert env.cfg['resample_frequency'] > env.max_steps
    assert [(r['scenario_id'], r['target_track_id']) for r in rows] == [
        (env.identity(i)['scenario_id'], env.identity(i)['target_track_id']) for i in range(env.size)]
    return env


def encode(agent, observations):
    return agent.model.encode(torch.as_tensor(observations, device=agent.device), None)


def observed_step(env, action, active):
    post, _, term, trunc = env.step(action, active)
    event = env.stats['event'].copy()
    if np.any(active & trunc & ~term & (env.stats["captured"] != 1)):
        raise RuntimeError('Native pre-reset observation missing')
    assert not np.any(active & env.replaced)
    signal = np.stack((env.stats['reward'], np.isin(event, [1, 2])), axis=-1).astype(np.float32)
    return post, signal, term, trunc, event


def proposals(agent, partner, kind, h, obs, prev_obs, previous, active, seed):
    install(agent, kind, True, h)
    agent.capture = True
    if kind != 'implicit':
        history, valid = history_np(prev_obs, obs, previous, active)
        put = lambda a: torch.as_tensor(a, device=agent.device)
        agent.context = Transition(agent, partner, kind, put(obs), put(history), put(valid), put(previous), put(active))
    torch.manual_seed(seed)
    x = torch.as_tensor(obs, device=agent.device)
    first = torch.ones(len(x), device=x.device, dtype=torch.bool)
    agent._plan_spowl(x, first, x.new_zeros(h, len(x), 2), True)
    actions, indices, mask = [v.numpy() for v in agent.candidates]
    agent.capture = False
    return actions.transpose(1, 2, 0, 3), indices, mask


@torch.no_grad()
def collect(agent, partner, env, source, seed):
    torch.manual_seed(seed)
    n, horizon = env.size, env.max_steps
    active = np.ones(n, dtype=bool)
    branch = source in ('P0', 'P1')
    z = encode(agent, env.obs)
    latent = torch.zeros((horizon + 1, n, z.shape[-1]), device=agent.device)
    latent[0] = z
    acts = np.zeros((horizon, n, 2), np.float32)
    signal = np.zeros_like(acts)
    lengths = np.zeros(n, np.int16)
    events = np.zeros((horizon,n), np.uint8)
    terminated = np.zeros((horizon,n), bool)
    truncated = np.zeros_like(terminated)
    prefix = np.zeros(n, np.int16)
    elite = np.zeros(n, bool)
    offsets = np.full(n, np.nan, np.float32)
    prev_obs = env.obs.copy()
    previous = np.zeros((n, 2), np.float32)
    rng = np.random.default_rng(seed)
    first = 5
    for t in range(horizon):
        if not active.any():
            break
        if source == 'random':
            action = agent.model.pi(z, None)[0].cpu().numpy()
        else:
            action = mean(agent, z).cpu().numpy()
        if t == first and branch:
            plans, ids, valid = proposals(agent, partner, source, 5, env.obs, prev_obs, previous, active, seed)
            picked = np.zeros((n,5,2), np.float32)
            for lane in np.flatnonzero(active):
                eligible = ids[lane, valid[lane]]
                elite[lane] = bool(len(eligible) and rng.random() < .5)
                pool = eligible if elite[lane] else np.setdiff1d(np.arange(plans.shape[1]), eligible)
                idx = rng.choice(pool)
                picked[lane] = plans[lane, idx]
                prefix[lane] = rng.choice([1, 1, 1, 3, 4, 5])
                offsets[lane] = np.linalg.norm(picked[lane,0] - action[lane])
        if branch and first <= t < first + 5:
            override = active & (prefix > t-first)
            action[override] = picked[override, t-first]
        previous, prev_obs = action.copy(), env.obs.copy()
        post, rc, term, trunc, ec = observed_step(env, action, active)
        latent[t+1] = encode(agent, post)
        acts[t,active] = action[active]
        signal[t,active] = rc[active]
        events[t,active] = ec[active]
        terminated[t] = term & active
        truncated[t] = trunc & active
        lengths += active
        active &= ~(term | trunc)
        z = encode(agent, env.obs)
    if active.any():
        raise RuntimeError('Incomplete native episodes')
    # In prefix episodes the first five steps add no training rows. Only the
    # chosen first action followed by Actor is a Qπ Monte Carlo transition.
    # Earlier prefix actions and stochastic-policy transitions use one-step TD.
    return dict(z=latent.cpu().numpy().transpose(1,0,2), action=acts.transpose(1,0,2),
                signal=signal.transpose(1,0,2), event=events.T,
                terminated=terminated.T, truncated=truncated.T, length=lengths,
                prefix=prefix, prefix_start=first, elite=elite, first_l2=offsets)


def collect_split(agent, partner, plan, split):
    if split not in plan:
        raise ValueError(split)
    folder = OUT / 'data' / split
    folder.mkdir(parents=True, exist_ok=True)
    rows = plan[split]
    split_index = ('cal_train', 'cal_val', 'cal_audit').index(split)
    counts, starts = Counter(), monotonic()
    network = None
    complete = sum(f.is_file() for f in folder.glob('*.npz'))
    done_here = 0
    for offset in range(0,len(rows),BLOCK):
        group = rows[offset:offset+BLOCK]
        seed = SEED + 10000 * split_index + offset
        for source in SOURCES:
            dest = folder / f'{source}_{offset:04d}.npz'
            if not dest.exists():
                with torch.no_grad():
                    env = open_batch(agent, group, seed, network)
                    network = env.network
                    try:
                        data = collect(agent, partner, env, source, seed)
                    finally:
                        env.close()
                tmp = dest.with_suffix('.tmp')
                with tmp.open('wb') as stream:
                    np.savez_compressed(stream, **data, scenario_id=[r['scenario_id'] for r in group],
                                        map_id=[r['map_id'] for r in group], target_track_id=[r['target_track_id'] for r in group])
                tmp.replace(dest)
                done_here += 1
                if done_here % 8 == 0 or done_here == 28:
                    remaining = 4*((len(rows)+BLOCK-1)//BLOCK) - complete - done_here
                    eta = (monotonic()-starts)*remaining/done_here
                    print(f'{split} maps covered {min(offset+len(group),len(rows))}/{len(rows)}, most recent {source}, elapsed {monotonic()-starts:.1f}s, same-split ETA {eta/60:.1f}min', flush=True)
            with np.load(dest) as data:
                counts[source] += int(data['length'].sum())
    write(OUT/'results'/f'collection_{split}.json', dict(maps=len(rows), source_steps=counts,
          seconds_this_invocation=monotonic()-starts))
    print(split, len(rows), counts, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('split', nargs='+', choices=('cal_train','cal_val','cal_audit'))
    args = parser.parse_args()
    cfg = read(OUT/'configs/critic_calibration_gate_a.json')
    assert cfg['tests']['PASS'] and cfg['original']
    plan = freeze()
    agent, partner = load_models(False)
    torch.set_float32_matmul_precision('high')
    for split in args.split:
        collect_split(agent, partner, plan, split)


if __name__ == '__main__':
    main()
