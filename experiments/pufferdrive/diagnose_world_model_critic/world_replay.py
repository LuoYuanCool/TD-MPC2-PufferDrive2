"""Per-dimension, open-loop diagnostics and occupancy of the saved replay ring."""

import numpy as np
import torch
import sys
import json
from diagnostic_common import FIXED, LABEL, MODELS, RAW, config, get_agent, run_dir, trajectories, write
from common import math as tdmath

sys.path.append(str(FIXED))
from analyze_online import replay_window_stats


def corr(x, y):
    if len(x) < 2 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def replay(model):
    path = run_dir(model)
    save = torch.load(
        path / "checkpoints" / LABEL / "resume.pt", mmap=True, weights_only=False, map_location="cpu"
    )
    fields = save["buffer"]["_storage"]["_storage"]
    capacity = len(fields["reward"])
    end = save["total_replay_rows"]
    loc = np.arange(max(0, end - capacity), end) % capacity
    reward = fields["reward"].numpy()[loc]
    events = fields["event"].numpy()[loc]
    episode = fields["episode"].numpy()[loc]
    finite = np.isfinite(reward)
    by_id = {}
    with (path / "logs" / (LABEL + "-episodes.jsonl")).open() as f:
        for j, line in enumerate(f):
            if not line.strip():
                continue
            r = json.loads(line)
            idx = int(r.get("replay_episode", j))
            if idx < save["episodes"]:
                by_id[idx] = r
    rows = [by_id[i] for i in range(save["episodes"])]
    matches = [by_id[int(i)] for i in np.unique(episode[finite])]
    success = sum(r["terminated"] for r in matches)
    time = sum(r["truncated"] for r in matches)
    source = sum(r.get("experience_source") == "womd_expert" for r in rows)
    online_rows = [r for r in rows if r.get("experience_source") != "womd_expert"]
    cum = np.cumsum([r["episode_length"] + 1 for r in online_rows])
    eviction = (
        online_rows[np.searchsorted(cum, capacity)]["env_steps"] if source and cum[-1] >= capacity else None
    )
    return dict(
        step=save["step"],
        updates=save["updates"],
        capacity_rows=capacity,
        transitions=int(finite.sum()),
        represented_episodes=len(matches),
        goals=success,
        timeouts=time,
        collision_episodes=sum(bool(r["collision_rate"]) for r in matches),
        offroad_episodes=sum(bool(r["offroad_rate"]) for r in matches),
        clean_timeouts=sum(
            bool(r["truncated"]) and not (r["collision_rate"] or r["offroad_rate"]) for r in matches
        ),
        positive_transitions=int((reward[finite] > 0).sum()),
        collision_transitions=int((events[finite] == 1).sum()),
        offroad_transitions=int((events[finite] == 2).sum()),
        explicitly_truncated_endpoints=time,
        expert_episodes_initial=source,
        expert_transitions_current=int((episode[finite] < source).sum()),
        eviction_online_step=eviction,
        **replay_window_stats(rows, config(model, False).horizon, capacity),
    )


def danger_masks(events):
    result = []
    for code in (1, 2):
        onset = (events == code) & np.r_[True, events[:-1] != code]
        critical = onset.copy()
        for delay in (1, 2):
            critical[:-delay] |= onset[delay:]
        result.append(critical)
    return result


def group_stats(w):
    if not len(w["t"]):
        return {"n": 0}
    truth, pred = w["reward"], w["pred"]
    err = pred - truth
    latent = np.sqrt(np.mean(w["mse"]))
    persist = np.sqrt(np.mean(w["persist"]))
    pos = w["term"]
    called = w["pterm"] > 0.5
    return dict(
        n=len(truth),
        latent_nrmse=latent,
        persistence_nrmse=persist,
        rmse_ratio=latent / persist if persist else None,
        unscaled_rmse=np.sqrt(w["raw_mse"].mean()),
        reward_mae=np.abs(err).mean(),
        reward_rmse=np.sqrt(np.mean(err**2)),
        reward_pearson=corr(pred, truth),
        reward_true_mean=truth.mean(),
        reward_predicted_mean=pred.mean(),
        nonpositive_predictions=int((pred <= 0).sum()),
        positives=int(pos.sum()),
        termination_calls=int(called.sum()),
        true_positive_termination=int((pos & called).sum()),
    )


@torch.inference_mode()
def world(model):
    base = RAW / model
    ds = trajectories(model)
    agent = get_agent(model, compiled=False)
    net, cfg = agent.model, agent.cfg
    maps, data = list(ds), list(ds.values())
    all_obs = np.concatenate([d["obs"] for d in data])
    all_z = torch.cat(
        [net.encode(x.cuda(), None).cpu() for x in torch.from_numpy(all_obs).split(512)]
    ).numpy()
    del all_obs
    scale = np.std(all_z, axis=0, dtype=np.float64)
    floor = 0.01
    normalizer = torch.as_tensor(np.maximum(scale, floor), device=agent.device, dtype=torch.float32)
    offsets = np.cumsum([0] + [len(d["obs"]) for d in data[:-1]])
    obs_stats = {}
    for key in ("all", "pre_collision", "pre_offroad", "normal"):
        vis, scene_counts = [], []
        for d in data:
            c, o = danger_masks(d["events"])
            normal = ~(c | o | (d["events"] != 0) | np.r_[False, d["events"][:-1] != 0])
            mask = {"all": np.ones(len(c), bool), "pre_collision": c, "pre_offroad": o, "normal": normal}[key]
            rows = d["visible"][mask]
            vis.append(rows)
            if len(rows):
                scene_counts.append([int((rows[:, col] > 0).any()) for col in (2, 3, 4, 5)])
        v = np.concatenate(vis)
        obs_stats[key] = dict(
            frames=len(v),
            frames_over_cap=int((v[:, 0] > 31).sum()),
            frames_full=int((v[:, 1] == 31).sum()),
            frames_with_vehicle_10m=int((v[:, 2] > 0).sum()),
            frames_missing_vehicle_10m=int((v[:, 3] > 0).sum()),
            frames_with_vehicle_5m=int((v[:, 4] > 0).sum()),
            frames_missing_vehicle_5m=int((v[:, 5] > 0).sum()),
            frames_missing_any_actor_10m=int((v[:, 6] > 0).sum()),
            near_vehicle_instances=int(v[:, 2].sum()),
            missed_near_instances=int(v[:, 3].sum()),
            maps_with_and_missing_10m_5m=np.sum(scene_counts, axis=0).tolist(),
        )
    world_stats = {}
    for h in range(1, cfg.horizon + 1):
        origins = []
        ends = []
        actions = []
        tags = []
        mid = []
        times = []
        real = []
        term = []
        for m, d, offset in zip(maps, data, offsets):
            L = len(d["actions"])
            n = L - h + 1
            if n <= 0:
                continue
            t = np.arange(n)
            c, o = danger_masks(d["events"])
            norm = ~(c | o | (d["events"] != 0) | np.r_[False, d["events"][:-1] != 0])
            rr = d["row"]
            target_reward = d["rewards"][t + h - 1]
            tr = rr["terminated"] & (t + h == L)
            origins.append(t + offset)
            ends.append(t + offset + h)
            actions.append(np.stack([d["actions"][t + k] for k in range(h)], axis=1))
            mid.extend([m] * n)
            times.extend(t)
            real.extend(target_reward)
            term.extend(tr)
            masks = dict(
                all=np.ones(n, bool),
                success=np.full(n, rr["terminated"]),
                collision=np.full(n, bool(rr["collision_rate"])),
                offroad=np.full(n, bool(rr["offroad_rate"])),
                timeout=np.full(n, rr["truncated"]),
                clean_timeout=np.full(
                    n, rr["truncated"] and not (rr["collision_rate"] or rr["offroad_rate"])
                ),
                pre_collision=c[t],
                pre_offroad=o[t],
                normal=norm[t],
                goal_step=tr,
                outside_goal_step=tr & (rr["start_goal_distance"] >= 2),
                hazard_step=d["events"][t + h - 1] > 0,
            )
            tags.append(masks)
        action = np.concatenate(actions)
        src, dst = np.concatenate(origins), np.concatenate(ends)
        results = []
        for start in range(0, len(src), 512):
            cut = slice(start, start + 512)
            z0 = torch.from_numpy(all_z[src[cut]]).cuda()
            goal_z = torch.from_numpy(all_z[dst[cut]]).cuda()
            a = torch.from_numpy(action[cut]).cuda()
            z = z0
            for j in range(h):
                if j == h - 1:
                    prediction = tdmath.two_hot_inv(net.reward(z, a[:, j], None), cfg).squeeze(-1)
                z = net.next(z, a[:, j], None)
            results.append(
                torch.stack(
                    [
                        ((z - goal_z) / normalizer).square().mean(-1),
                        ((z0 - goal_z) / normalizer).square().mean(-1),
                        (z - goal_z).square().mean(-1),
                        prediction,
                        net.termination(z, None).squeeze(-1),
                    ],
                    1,
                )
                .cpu()
                .numpy()
            )
        out = np.concatenate(results)
        w = dict(
            map_id=np.array(mid),
            t=np.array(times),
            reward=np.asarray(real),
            term=np.array(term),
            mse=out[:, 0],
            persist=out[:, 1],
            raw_mse=out[:, 2],
            pred=out[:, 3],
            pterm=out[:, 4],
        )
        masks = {k: np.concatenate([tag[k] for tag in tags]) for k in tags[0]}
        np.savez_compressed(base / f"world-h{h}.npz", **w, **{"mask_" + k: v for k, v in masks.items()})
        world_stats[h] = {k: group_stats({n: v[mask] for n, v in w.items()}) for k, mask in masks.items()}
    np.savez(base / "latent-scale.npz", empirical_std=scale, floor=floor)
    rows = [d["row"] for d in data]
    a = np.concatenate([d["actions"] for d in data])
    evals = dict(
        scenes=len(rows),
        transitions=len(a),
        goals=sum(r["terminated"] for r in rows),
        outside_goals=sum(r["terminated"] and r["start_goal_distance"] >= 2 for r in rows),
        clean_outside_goals=sum(
            r["terminated"]
            and r["start_goal_distance"] >= 2
            and not (r["collision_rate"] or r["offroad_rate"])
            for r in rows
        ),
        collisions=sum(bool(r["collision_rate"]) for r in rows),
        offroads=sum(bool(r["offroad_rate"]) for r in rows),
        timeouts=sum(r["truncated"] for r in rows),
        mean_return=np.mean([r["total_reward"] for r in rows]),
        saturation_99=np.mean(abs(a) >= 0.99, axis=0).tolist(),
        lower_99=np.mean(a <= -0.99, axis=0).tolist(),
        upper_99=np.mean(a >= 0.99, axis=0).tolist(),
    )
    return dict(
        evaluation=evals,
        scale_floor=floor,
        dimensions_clipped=int((scale < floor).sum()),
        scale_quantiles=np.quantile(scale, [0, 0.25, 0.5, 0.75, 1]).tolist(),
        world=world_stats,
        visibility=obs_stats,
    )


if __name__ == "__main__":
    for model in MODELS:
        r = world(model)
        r["replay"] = replay(model)
        write(RAW / model / "world-replay.json", r)
        print(model, r["evaluation"], flush=True)
