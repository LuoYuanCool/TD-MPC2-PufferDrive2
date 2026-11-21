"""Paired native continuations for direct Q ranking and for the MPPI score decomposition."""

import argparse
import numpy as np
import torch
from diagnostic_common import MODELS, RAW, ScenarioBatch, get_agent, ids, read, trajectories, write
from planner_trace import trace, scores, terminal_q
from common import math as tdmath

NAMES = ("mppi", "actor", "coast", "brake", "left", "right", "accelerate", "best_elite", "original_scalar")
REPEATS = {"closed": 3, "planned": 2}


def choose_anchors(data):
    rng = np.random.default_rng(57123)
    pools = {key: [] for key in ("outside_goal", "inside_goal", "collision", "offroad", "clean_timeout")}
    for model in MODELS:
        for mid, d in data[model].items():
            r = d["row"]
            if r["terminated"]:
                pools["inside_goal" if r["start_goal_distance"] < 2 else "outside_goal"].append((model, mid))
            else:
                if r["collision_rate"]:
                    pools["collision"].append((model, mid))
                if r["offroad_rate"]:
                    pools["offroad"].append((model, mid))
                if not (r["collision_rate"] or r["offroad_rate"]):
                    pools["clean_timeout"].append((model, mid))
    for p in pools.values():
        rng.shuffle(p)
    selected, used = [], set()
    for label, quota in (
        ("outside_goal", 16),
        ("inside_goal", 4),
        ("offroad", 28),
        ("collision", 32),
        ("clean_timeout", 112),
    ):
        count = 0
        for model, mid in pools[label]:
            if count >= quota or len(selected) == 112:
                break
            if mid in used:
                continue
            d = data[model][mid]
            length = d["row"]["length"]
            target = length - 1
            if label in ("collision", "offroad"):
                target = int(np.flatnonzero(d["events"] == (1 if label == "collision" else 2))[0])
                t = max(0, target - (0, 1, 2, 5)[count % 4])
            elif label == "outside_goal":
                t = max(0, target - (0, 1, 3, max(1, length // 2))[count % 4])
            elif label == "clean_timeout":
                t = int(rng.integers(*((0, 25), (30, 60), (65, 86))[count % 3]))
            else:
                t = 0
            selected.append(dict(source=model, map_id=mid, t=t, stratum=label, reference_event_t=target))
            used.add(mid)
            count += 1
    assert len(selected) == len(used) == 112
    rng.shuffle(selected)
    for i, row in enumerate(selected):
        row["state_id"] = i
    return selected


def restored(cfg, batch_anchors, ds):
    """Replay the exact history and compare observations, events and rewards at every step."""
    b = len(ds)
    env = ScenarioBatch(
        cfg.drive_validation_dir, cfg.drive_num_maps, b, cfg.drive_eval_seed, cfg.drive_workers
    )
    env.reset([r["map_id"] for r in batch_anchors])
    times = np.array([r["t"] for r in batch_anchors])
    assert np.array_equal(env.obs, np.stack([d["obs"][0] for d in ds]))
    actions = np.zeros((b, 2), np.float32)
    for t in range(max(times)):
        mask = t < times
        for i in np.flatnonzero(mask):
            actions[i] = ds[i]["actions"][t]
        env.step(actions, selected=mask)
        for i in np.flatnonzero(mask):
            if (
                not np.array_equal(env.obs[i], ds[i]["obs"][t + 1])
                or env.reward[i] != ds[i]["rewards"][t]
                or env.event[i] != ds[i]["events"][t]
                or env.terminated[i]
                or env.truncated[i]
            ):
                raise ValueError(f"Native prefix mismatch at map {batch_anchors[i]['map_id']} time {t}")
    return env


def warm_start(agent, batch_anchors, ds, seed):
    b = len(ds)
    times = np.array([r["t"] for r in batch_anchors])
    previous = torch.zeros_like(agent.plan_mean)
    torch.manual_seed(seed)
    for j in range(max(times)):
        obs = np.stack([d["obs"][min(t, j)] for d, t in zip(ds, times)])
        saved = previous.clone()
        agent.act_batch(obs, np.full(b, j == 0), True, previous)
        stopped = torch.as_tensor(j >= times, device=agent.device)
        previous[:, stopped] = saved[:, stopped]
    return previous


def make_candidates(agent, obs, tapped, anchors):
    device = agent.device
    b = len(obs)
    actions = np.zeros((b, len(NAMES), 2), np.float32)
    actions[:, 0] = tapped["chosen"]
    actions[:, 1] = tapped["actor"]
    actions[:, 3, 0] = np.clip(-obs[:, 2] * 100 / 0.4, -1, 1)
    actions[:, 4, 1], actions[:, 5, 1], actions[:, 6, 0] = 0.5, -0.5, 1
    actions[:, 7] = tapped["best_seq"][:, 0]
    actions[:, 8] = tapped["scalar"]
    z = agent.model.encode(torch.as_tensor(obs, device=device), None)
    pair = torch.as_tensor(tapped["pair"], device=device)
    eps = torch.as_tensor(tapped["eps"], device=device)
    rows, mappings = [], []
    for i in range(b):
        mapping = []
        for col in range(len(NAMES)):
            same = next(
                (old for old in mapping if np.max(np.abs(actions[i, col] - actions[i, old])) <= 1e-6), col
            )
            mapping.append(same)
        mappings.append(mapping)
    for col, name in enumerate(NAMES):
        seq = tapped["seq"].copy()
        seq[:, 0] = actions[:, col]
        seq_t = torch.as_tensor(seq, device=device).transpose(0, 1)
        h, tq, alive, boot, score, _ = scores(agent, z, seq_t, eps, pair)
        q = (
            tdmath.two_hot_inv(agent.model.Q(z, seq_t[0], None, return_type="all"), agent.cfg)[:, :, 0]
            .T.cpu()
            .numpy()
        )
        for i, anchor in enumerate(anchors):
            if col != mappings[i][col]:
                continue
            distance = np.linalg.norm(tapped["bank"][i] - actions[i, col], axis=-1)
            final_elites = tapped["final_elites"][i]
            row = dict(
                state_id=anchor["state_id"],
                name=name,
                aliases=[NAMES[j] for j in range(len(NAMES)) if mappings[i][j] == col],
                action=actions[i, col].tolist(),
                plan_sequence=seq[i].tolist(),
                q_heads=q[i].tolist(),
                heads=tapped["pair"].tolist(),
                q1=float(q[i, tapped["pair"][0]]),
                q2=float(q[i, tapped["pair"][1]]),
                q=float(np.mean(q[i, tapped["pair"]])),
                plan_h=float(h[i, 0]),
                plan_q=float(tq[i, 0]),
                plan_alive=bool(alive[i, 0]),
                plan_boot=float(boot[i, 0]),
                plan_score=float(score[i, 0]),
                min_action_distance=float(distance.min()),
                final_elite_min_distance=float(distance[-1, final_elites].min()),
                nearby_all=int((distance <= 0.1).sum()),
                nearby_elite=int((distance[-1, final_elites] <= 0.1).sum()),
            )
            if col == 0:
                row.update(
                    plan_h=float(tapped["exact_reward"][i]),
                    plan_q=float(tapped["exact_q"][i]),
                    plan_alive=bool(tapped["survive"][i]),
                    plan_boot=float(tapped["exact_boot"][i]),
                    plan_score=float(tapped["exact_score"][i]),
                    elite_rank=int(tapped["elite_rank"][i]),
                    sampled_index=int(tapped["selected_idx"][i]),
                    best_sampled_score=float(tapped["best_score"][i]),
                    best_sampled_sequence=tapped["best_seq"][i].tolist(),
                    reconstruction_error=float(tapped["reconstruct_error"][i]),
                )
            rows.append(row)
    return actions, np.asarray(mappings), rows


def simulate(agent, anchors, ds, tap, actions, mappings, col, mode, rep, seed, storage):
    cfg = agent.cfg
    b, horizon = len(ds), cfg.horizon
    selected = mappings[:, col] == col
    if not selected.any():
        return []
    env = restored(cfg, anchors, ds)
    remain = np.array([env.max_episode_steps - r["t"] for r in anchors])
    prev = tap["mean"].clone()
    first = np.zeros(b, bool)
    rewards = np.zeros((b, env.max_episode_steps), np.float32)
    events = np.zeros_like(rewards, dtype=np.uint8)
    moves = np.zeros((*rewards.shape, 2), np.float32)
    alive = selected.copy()
    ended = np.zeros(b, int)
    reached = np.zeros(b, bool)
    true_q = np.zeros(b)
    true_halive = np.zeros(b, bool)
    terminal_action = np.zeros((b, 2), np.float32)
    seq = tap["seq"].copy()
    seq[:, 0] = actions[:, col]
    torch.manual_seed(seed)
    for k in range(max(remain)):
        if mode == "planned" and k == horizon:
            z = agent.model.encode(torch.as_tensor(env.obs, device=agent.device), None)
            act, q = terminal_q(
                agent,
                z,
                torch.as_tensor(tap["eps"], device=agent.device),
                torch.as_tensor(tap["pair"], device=agent.device),
            )
            move = act.cpu().numpy()
            true_halive[:] = alive
            true_q[alive] = q[:, 0].cpu().numpy()[alive]
            terminal_action[alive] = move[alive]
        elif k == 0 or (mode == "planned" and k < horizon):
            move = seq[:, k]
        else:
            move = agent.act_batch(env.obs, first, True, prev)
        # Under a forced multi-action prefix, advance the planner memory just as when a control is overridden.
        if mode == "planned" and 0 < k <= horizon:
            agent.act_batch(env.obs, first, True, prev)
        env.step(move, selected=alive)
        rewards[alive, k] = env.reward[alive]
        events[alive, k] = env.event[alive]
        moves[alive, k] = move[alive]
        just_ended = alive & (env.terminated | env.truncated)
        ended[just_ended] = k + 1
        reached[just_ended] = env.terminated[just_ended]
        alive &= ~just_ended
        if not alive.any():
            break
    assert not alive.any() and np.all(ended[selected] > 0)
    result = []
    for i in np.flatnonzero(selected):
        n = ended[i]
        r = rewards[i, :n].astype(np.float64)
        e = events[i, :n]
        discounted = cfg_discount(agent, n) * r
        key = f"{anchors[i]['state_id']}_{col}_{mode}_{rep}"
        storage[key] = np.column_stack([moves[i, :n], r, e]).astype(np.float32)
        result.append(
            dict(
                state_id=anchors[i]["state_id"],
                name=NAMES[col],
                mode=mode,
                repeat=rep,
                seed=seed,
                length=int(n),
                goal=bool(reached[i]),
                collision=bool((e == 1).any()),
                offroad=bool((e == 2).any()),
                first_event=int(e[0]),
                undiscounted=float(r.sum()),
                G=float(discounted.sum()),
                true_h=float(discounted[:horizon].sum()),
                tail=float(discounted[horizon:].sum()),
                real_h_alive=bool(true_halive[i]) if mode == "planned" else None,
                real_terminal_q=float(true_q[i]) if mode == "planned" else None,
                real_terminal_action=terminal_action[i].tolist()
                if mode == "planned" and true_halive[i]
                else None,
                distance_at_end=float(200 * np.linalg.norm(env.obs[i, :2])),
            )
        )
    env.close()
    return result


def cfg_discount(agent, n):
    return agent.discount ** np.arange(n, dtype=np.float64)


@torch.inference_mode()
def run(model, anchors, data):
    base = RAW / model
    agent = get_agent(model)
    cfg = agent.cfg
    for offset in range(0, len(anchors), cfg.drive_envs):
        output = base / f"branches-{offset:03d}.json"
        if output.exists():
            continue
        group = anchors[offset : offset + cfg.drive_envs]
        ds = [data[r["source"]][r["map_id"]] for r in group]
        obs = np.stack([d["obs"][r["t"]] for d, r in zip(ds, group)])
        seed = 701123 + offset * 100
        previous = warm_start(agent, group, ds, seed)
        tapped = trace(agent, obs, np.array([r["t"] == 0 for r in group]), previous, seed + 1)
        acts, mappings, candidates = make_candidates(agent, obs, tapped, group)
        np.savez_compressed(
            base / f"planner-{offset:03d}.npz",
            states=[r["state_id"] for r in group],
            candidates=tapped["bank"],
            values=tapped["bank_value"],
            last_elites=tapped["final_elites"],
            terminal_eps=tapped["eps"],
            selected_mean=tapped["mean"].cpu().numpy(),
            warm_start=previous.cpu().numpy(),
        )
        paths, returns = {}, []
        for mode, repeats in REPEATS.items():
            for rep in range(repeats):
                # Same random stream per lane and time for every candidate, including MPPI warm starts.
                for col in range(len(NAMES)):
                    returns.extend(
                        simulate(
                            agent, group, ds, tapped, acts, mappings, col, mode, rep, seed + 100 + rep, paths
                        )
                    )
        np.savez_compressed(base / f"counterfactual-{offset:03d}.npz", **paths)
        write(output, dict(candidates=candidates, rollouts=returns))
        print(f"{model}: {offset + len(group)}/{len(anchors)} shared states complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+", choices=MODELS)
    args = parser.parse_args()
    assert ids("online") == ids("expert")
    data = {m: trajectories(m) for m in MODELS}
    anchors = choose_anchors(data)
    state_file = RAW / "shared-states.json"
    if state_file.exists() and read(state_file) != anchors:
        raise ValueError("Shared anchor histories changed; keep the existing diagnostic results separate.")
    write(state_file, anchors)
    for model in args.models:
        run(model, anchors, data)
