"""Match the TD target's stochastic policy prior and its treatment of time limits."""

import argparse
import time
import numpy as np
import torch
from diagnostic_common import MODELS, RAW, get_agent, read, trajectories, write
from branches import restored, NAMES
from common import math as tdmath


def at_time_limit(agent, obs, draws):
    z = agent.model.encode(torch.as_tensor(obs, device=agent.device), None)
    z = z[:, None].expand(-1, draws.shape[1], -1)
    mu, ls = agent.model._pi(z).chunk(2, -1)
    ls = tdmath.log_std(ls, agent.model.log_std_min, agent.model.log_std_dif)
    a = (mu + ls.exp() * draws).tanh()
    qs = tdmath.two_hot_inv(agent.model.Q(z, a, None, target=True, return_type="all"), agent.cfg).squeeze(-1)
    ordered = qs.sort(dim=0).values
    weights = torch.arange(agent.cfg.num_q - 1, -1, -1, device=z.device)[:, None, None]
    return ((ordered * weights).sum(0) / weights.sum()).mean(1).cpu().numpy()


@torch.inference_mode()
def run(model, anchors, data, follow):
    agent = get_agent(model, False)
    cfg = agent.cfg
    base = RAW / model
    for offset in range(0, len(anchors), cfg.drive_envs):
        src = base / f"branches-{offset:03d}.json"
        while follow and not src.exists():
            time.sleep(4)
        if not src.exists():
            break
        dest = base / f"continuation-{offset:03d}.json"
        if dest.exists():
            continue
        group = anchors[offset : offset + cfg.drive_envs]
        ds = [data[r["source"]][r["map_id"]] for r in group]
        packet = read(src)
        rollouts = {
            (r["state_id"], r["name"], r["repeat"]): r for r in packet["rollouts"] if r["mode"] == "closed"
        }
        lookup = {(c["state_id"], c["name"]): c for c in packet["candidates"]}
        b = len(group)
        gen = torch.Generator(device=agent.device)
        gen.manual_seed(230119 + offset)
        eps = torch.randn(3, 90, b, 2, device=agent.device, generator=gen)
        tail_eps = torch.randn(3, b, 16, 2, device=agent.device, generator=gen)
        archive = np.load(base / f"counterfactual-{offset:03d}.npz")
        result = []
        for rep in range(3):
            for col, name in enumerate(NAMES):
                enabled = np.array([(s["state_id"], name) in lookup for s in group])
                if not enabled.any():
                    continue
                for policy in ("closed", "prior"):
                    env = restored(cfg, group, ds)
                    active = enabled.copy()
                    ret = np.zeros(b)
                    goals = np.zeros(b, bool)
                    danger = np.zeros(b, bool)
                    length = np.zeros(b, int)
                    a0 = np.zeros((b, 2), np.float32)
                    literal = []
                    for i, s in enumerate(group):
                        if enabled[i]:
                            a0[i] = lookup[s["state_id"], name]["action"]
                        literal.append(
                            archive[f"{s['state_id']}_{col}_closed_{rep}"]
                            if enabled[i] and policy == "closed"
                            else None
                        )
                    for k in range(90):
                        if policy == "closed":
                            a = np.zeros_like(a0)
                            for i in np.flatnonzero(active):
                                a[i] = literal[i][k, :2]
                        elif k == 0:
                            a = a0
                        else:
                            z = agent.model.encode(torch.as_tensor(env.obs, device=agent.device), None)
                            mu, ls = agent.model._pi(z).chunk(2, -1)
                            ls = tdmath.log_std(ls, agent.model.log_std_min, agent.model.log_std_dif)
                            a = (mu + ls.exp() * eps[rep, k]).tanh().cpu().numpy()
                        env.step(a, selected=active)
                        if policy == "closed":
                            for i in np.flatnonzero(active):
                                assert env.reward[i] == literal[i][k, 2] and env.event[i] == literal[i][k, 3]
                        ret[active] += agent.discount**k * env.reward[active].astype(float)
                        danger[active] |= env.event[active] > 0
                        ended = env.terminated | env.truncated
                        goals[ended] = env.terminated[ended]
                        length[ended] = k + 1
                        active &= ~ended
                        if not active.any():
                            break
                    assert not active.any()
                    v = at_time_limit(agent, env.obs, tail_eps[rep])
                    for i in np.flatnonzero(enabled):
                        key = group[i]["state_id"]
                        if policy == "closed":
                            r = rollouts[key, name, rep]
                            assert length[i] == r["length"] and abs(ret[i] - r["G"]) < 1e-8
                        boot = 0.0 if goals[i] else agent.discount ** int(length[i]) * float(v[i])
                        result.append(
                            dict(
                                state_id=key,
                                name=name,
                                repeat=rep,
                                policy=policy,
                                G=ret[i],
                                length=int(length[i]),
                                goal=bool(goals[i]),
                                danger=bool(danger[i]),
                                discounted_timeout_boot=boot,
                                target_return=ret[i] + boot,
                            )
                        )
                    env.close()
        archive.close()
        write(dest, result)
        print(model, offset + b, "continuation control states", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--follow", action="store_true")
    opt = parser.parse_args()
    anchors = read(RAW / "shared-states.json")
    data = {m: trajectories(m) for m in MODELS}
    for m in MODELS:
        run(m, anchors, data, opt.follow)
