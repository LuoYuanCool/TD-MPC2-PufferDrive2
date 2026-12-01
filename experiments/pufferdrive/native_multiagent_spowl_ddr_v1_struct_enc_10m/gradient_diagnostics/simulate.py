"""Branch from identical native/DDR/background states with a shared closed-loop tail."""
import csv
from copy import deepcopy
from hashlib import sha256
import json

import numpy as np
import torch

from collect import HORIZONS, OUT, RAW, make_env, model, write_csv
from differentiate import CASES, mean_actor, tensor
from mixed_env import ARRAYS, CAP, native_copy, rng_copy


def capture(env, i):
    e = env.envs[i]
    hidden = slice(i*CAP,(i+1)*CAP)
    return dict(tick=int(env.ticks[i]), scene=env.identity(i), actor=native_copy(env.ptrs[i]),
                arrays={k:getattr(e,k).copy() for k in ARRAYS}, obs=env.obs[i].copy(),
                h=env.h[hidden].cpu().numpy(), c=env.c[hidden].cpu().numpy(),
                ddr=env.dense.life[i].copy())


def restore(env, slots, libc, state):
    env.rng.bit_generator.state = deepcopy(state)
    for i, s in slots.items():
        if env.identity(i) != s["scene"]:
            raise ValueError("Branch native scene/ego differs from the snapshot")
        e = env.envs[i]
        native_copy(env.ptrs[i], s["actor"])
        for k, array in s["arrays"].items():
            getattr(e,k)[:] = array
        env.ticks[i] = e.tick = s["tick"]
        env.obs[i] = s["obs"]
        hidden = slice(i*CAP,(i+1)*CAP)
        env.h[hidden].copy_(torch.from_numpy(s["h"]))
        env.c[hidden].copy_(torch.from_numpy(s["c"]))
        env.dense.life[i] = s["ddr"]
    rng_copy(libc)
    for i, s in slots.items():
        live = capture(env,i)
        if (live["actor"] != s["actor"] or live["tick"] != s["tick"]
                or any(not np.array_equal(live[k],s[k]) for k in ("h","c","ddr","obs"))
                or any(not np.array_equal(live["arrays"][k],s["arrays"][k]) for k in ARRAYS)):
            raise RuntimeError(f"State restore differs before branch: {s['scene']}")
    if rng_copy() != libc or env.rng.bit_generator.state != state:
        raise RuntimeError("Native branch initial RNG mismatch")


def collect_slots(env, data, anchors):
    slots = {}
    rng_copy(data["rng_after"].tobytes())
    max_obs = max_reward = 0.
    for t in range(max(r["tick"] for r in anchors)+1):
        active = t<data["length"]
        max_obs = max(max_obs, float(np.max(abs(env.obs[active]-data["obs"][active,t]))))
        if max_obs > 1e-5:
            raise RuntimeError(f"Prefix observation mismatch at map {env.maps[0]}, tick {t}: {max_obs}")
        for r in anchors:
            if r["tick"] == t:
                i = r["lane"]
                if r["target_track_id"] != env.identity(i)["target_track_id"] or r["scenario_id"] != env.identity(i)["scenario_id"]:
                    raise RuntimeError("Anchor identity mismatch")
                slots[i] = capture(env,i)
        if len(slots) == len(anchors):
            break
        _, reward, term, trunc = env.step(data["action"][:,t], active)
        max_reward = max(max_reward, float(np.max(abs(reward[active]-data["reward"][active,t]))))
        if (max_reward > 1e-6 or not np.array_equal(env.stats["event"][active], data["event"][active,t])
                or not np.array_equal(term[active],data["term"][active,t])
                or not np.array_equal(trunc[active],data["trunc"][active,t])):
            raise RuntimeError(f"Prefix event, reward or boundary mismatch at map {env.maps[0]}, tick {t}")
    return slots, max_obs, max_reward


@torch.no_grad()
def run_branch(agent, env, slots, libc, rng, horizon, action):
    restore(env, slots, libc, rng)
    selected = np.array(list(slots))
    alive = np.zeros(env.size,bool)
    alive[selected] = True
    executed = np.zeros(env.size,int)
    totals = np.zeros((env.size,6),np.float64)
    events = np.zeros((env.size,4),int)
    gate = np.zeros((env.size,2),bool)
    minimum_ttc = np.full(env.size,3.,float)
    checksum = sha256()
    work = np.zeros((env.size,2), np.float32)
    for t in range(env.max_steps):
        if t < horizon:
            work[selected] = action[:,t]
        else:
            ix = np.flatnonzero(alive)
            z = agent.model.encode(tensor(agent, env.obs[ix]), None)
            work[ix] = mean_actor(agent,z).cpu().numpy()
        if not np.isfinite(work[alive]).all() or (abs(work[alive])>1.000001).any():
            raise ValueError("Branch produced invalid normalized controls")
        nxt, r, term, trunc = env.step(work, alive)
        event = env.stats["event"].copy()
        if not np.isin(event[alive],[0,1,2]).all() or (env.ticks[alive]>env.max_steps).any():
            raise ValueError("Invalid native branch event or episode boundary")
        c = event != 0
        if np.any(term[alive] != env.stats["reached"][alive]):
            raise ValueError("Branch term differs from native goal flag")
        rr = r[alive].astype(np.float64)*agent.discount**t
        cc = c[alive]*agent.cost_discount**t
        totals[alive,0] += rr
        totals[alive,1] += cc
        totals[alive,4] += env.stats["reward"][alive]
        totals[alive,5] += env.stats["speed"][alive]
        events[alive,0] += event[alive]==1
        events[alive,1] += event[alive]==2
        if t < horizon:
            totals[alive,2] += rr
            totals[alive,3] += cc
            events[alive,2] += event[alive]==1
            events[alive,3] += event[alive]==2
        gate[alive,0] |= term[alive]
        gate[alive,1] |= trunc[alive]
        minimum_ttc[alive] = np.minimum(minimum_ttc[alive],env.dense.components[alive,env.ix["ttc_capped_s"]])
        executed += alive
        checksum.update(nxt[alive].tobytes())
        checksum.update(r[alive].tobytes())
        checksum.update(event[alive].tobytes())
        checksum.update(term[alive].tobytes())
        checksum.update(trunc[alive].tobytes())
        alive &= ~(term | trunc)
        if not alive.any():
            break
    if alive.any():
        raise RuntimeError("A branch did not reach native goal or time limit")
    names = ("reward","cost","prefix_reward","prefix_cost","native_reward","speed_sum")
    labels = ("collision_steps","offroad_steps","prefix_collision_steps","prefix_offroad_steps")
    results = [dict(zip(names,totals[i].tolist())) | dict(zip(labels,events[i].tolist())) |
        dict(executed_steps=int(executed[i]), success=bool(gate[i,0]), truncated=bool(gate[i,1]),
             incident=bool(events[i,:2].any()), prefix_incident=bool(events[i,2:].any()),
             minimum_ttc_s=float(minimum_ttc[i])) for i in selected]
    return results, checksum.hexdigest()


def simulate():
    agent, _ = model()
    with (OUT/"anchors.csv").open(newline="") as stream:
        anchors = list(csv.DictReader(stream))
    for row in anchors:
        for k in ("offset","lane","tick","state_id","map_id","target_track_id"):
            row[k] = int(row[k])
    with np.load(RAW/"actions.npz") as d:
        base, variants = d["actions"],d["variants"]
    network = None
    records, checks = [], []
    for offset in sorted({a["offset"] for a in anchors}):
        part = RAW/f"branches-{offset:03d}.json"
        if part.exists():
            cached = json.loads(part.read_text())
            records.extend(cached["records"])
            checks.append(cached["verification"])
            continue
        chosen = [a for a in anchors if a["offset"]==offset]
        with np.load(RAW/f"validation-{offset:03d}.npz") as stream:
            data = dict(stream)
        rng_copy(data["rng_before"].tobytes())
        env = make_env(agent.cfg,data["map_id"].tolist(),network)
        part_records = []
        try:
            network = env.network
            slots, obs_error, reward_error = collect_slots(env,data,chosen)
            by_lane = {a["lane"]:a for a in chosen}
            chosen = [by_lane[i] for i in slots]
            ids = [a["state_id"] for a in chosen]
            rng = env.rng.bit_generator.state
            libc = rng_copy()
            # Bracket the variants with two nominal replays. The checksum includes
            # every executed target observation, reward, safety event and boundary.
            nominal = {}
            baseline_checks = 0
            for h in HORIZONS:
                nominal[h] = run_branch(agent,env,slots,libc,rng,h,base[ids])
            for j,(h,direction_size,key) in enumerate(CASES):
                for side, name in enumerate(("plus","minus")):
                    result, _ = run_branch(agent,env,slots,libc,rng,h,variants[side,j,ids])
                    for a,b,ref in zip(chosen,result,nominal[h][0]):
                        part_records.append(dict(state_id=a["state_id"],scenario_id=a["scenario_id"],
                            horizon=h,delta=direction_size,direction=key,side=name,**b,
                            **{f"base_{k}":v for k,v in ref.items()}))
            for h in HORIZONS:
                if run_branch(agent,env,slots,libc,rng,h,base[ids]) != nominal[h]:
                    raise RuntimeError(f"Nominal branch differed on replay, group {offset}, H={h}")
                baseline_checks += len(chosen)
            check = dict(offset=offset,anchors=len(chosen),prefix_obs_max=obs_error,
                         prefix_ddr_max=reward_error,duplicate_baselines=baseline_checks,
                         identical_snapshot_restores=len(chosen)*(2*len(CASES)+2*len(HORIZONS)))
            tmp = part.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(records=part_records,verification=check)))
            tmp.replace(part)
            records.extend(part_records)
            checks.append(check)
        finally:
            env.close()
        print(f"Real branches {len(records)}/{len(anchors)*len(CASES)*2} | replay group {offset}",flush=True)
    write_csv("real_branches.csv",records)
    (OUT/"snapshot_checks.json").write_text(json.dumps(checks,indent=2))
    print("All paired native branches and identical baseline checks completed.",flush=True)


if __name__ == "__main__":
    simulate()
