"""Test whether the dynamics predict the changes caused by changing only the first control."""

import itertools
import numpy as np
import torch
from diagnostic_common import MODELS, RAW, get_agent, read, trajectories, write
from branches import restored, NAMES
from common import math as tdmath


@torch.inference_mode()
def run(model, anchors, data):
    agent = get_agent(model, False)
    base = RAW / model
    sd = np.load(base / "latent-scale.npz")
    scale = np.maximum(sd["empirical_std"], sd["floor"])
    records = []
    for offset in range(0, len(anchors), agent.cfg.drive_envs):
        path = base / f"branches-{offset:03d}.json"
        group = anchors[offset : offset + 16]
        ds = [data[r["source"]][r["map_id"]] for r in group]
        table = {(r["state_id"], r["name"]): r for r in read(path)["candidates"]}
        states = [{} for r in group]
        for col, name in enumerate(NAMES):
            use = np.array([(a["state_id"], name) in table for a in group])
            if not use.any():
                continue
            env = restored(agent.cfg, group, ds)
            action = np.zeros((len(group), 2), np.float32)
            for i in np.flatnonzero(use):
                action[i] = table[group[i]["state_id"], name]["action"]
            z = agent.model.encode(torch.as_tensor(env.obs, device=agent.device), None)
            a = torch.as_tensor(action, device=agent.device)
            pred = agent.model.next(z, a, None).cpu().numpy() / scale
            r = tdmath.two_hot_inv(agent.model.reward(z, a, None), agent.cfg).squeeze(-1).cpu().numpy()
            env.step(action, selected=use)
            target = (
                agent.model.encode(torch.as_tensor(env.obs, device=agent.device), None).cpu().numpy() / scale
            )
            for i in np.flatnonzero(use):
                states[i][name] = (pred[i], target[i], r[i], env.reward[i], int(env.event[i]))
            env.close()
        for a, st in zip(group, states):
            for ca, cb in itertools.combinations(st, 2):
                pa, za, ra, ga, ea = st[ca]
                pb, zb, rb, gb, eb = st[cb]
                p = pa - pb
                target = za - zb
                records.append(
                    dict(
                        state=a["state_id"],
                        a=ca,
                        b=cb,
                        true_delta_sq=np.mean(target**2),
                        pred_delta_sq=np.mean(p**2),
                        error_sq=np.mean((p - target) ** 2),
                        dot=np.mean(p * target),
                        true_reward_diff=float(ga - gb),
                        pred_reward_diff=float(ra - rb),
                        different_event=bool(ea != eb),
                    )
                )
    import csv

    with (base / "first-action-effects.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(records)
    s = np.mean([r["true_delta_sq"] for r in records])
    p = np.mean([r["pred_delta_sq"] for r in records])
    outcome = dict(
        pairs=len(records),
        true_rms=np.sqrt(s),
        pred_rms=np.sqrt(p),
        relative_error=np.sqrt(np.mean([r["error_sq"] for r in records]) / s),
        cosine=np.mean([r["dot"] for r in records]) / np.sqrt(p * s),
    )
    for label, subset in (
        ("all", records),
        ("changes_native_event", [r for r in records if r["different_event"]]),
        ("large_reward_difference", [r for r in records if abs(r["true_reward_diff"]) > 0.1]),
    ):
        if subset:
            tr = np.array([r["true_reward_diff"] for r in subset])
            pr = np.array([r["pred_reward_diff"] for r in subset])
            outcome[label] = dict(
                n=len(subset),
                states=len({r["state"] for r in subset}),
                mae=abs(tr - pr).mean(),
                correct_sign=np.mean((tr * pr)[tr != 0] > 0) if np.any(tr != 0) else None,
            )
    write(base / "action-effects.json", outcome)
    print(model, outcome, flush=True)


if __name__ == "__main__":
    data = {m: trajectories(m) for m in MODELS}
    anchors = read(RAW / "shared-states.json")
    for m in MODELS:
        run(m, anchors, data)
