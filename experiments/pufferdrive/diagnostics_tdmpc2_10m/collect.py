"""Replay the fixed validation once; observe the selected elite throughout the original planner."""
from time import perf_counter

from diagnostic_io import (ROOT, RAW, DDR, PPO_WEIGHT, IDS, SEED, GROUP, array, atomic_json, atomic_csv,
                           clean, flags, load, make_agent, make_env, np, ppo, preflight, rng_copy, scene_table,
                           torch, Trips)
from planner_observer import observe_planner


@torch.no_grad()
def main():
    preflight()
    start = perf_counter()
    agent = make_agent()
    planner = observe_planner(agent)
    plain = torch.compile(agent._plan_batch, options={"triton.cudagraphs": False})
    archived = scene_table(DDR / "per_scene_10m_mppi.csv")
    rows, parity = [], []
    background = target = None
    for offset in range(0, len(IDS), GROUP):
        maps = IDS[offset:offset + GROUP]
        setup_rng = rng_copy()
        env = make_env(agent, maps, background)
        background = env.network
        try:
            if target is None:
                target = ppo.target_network(env.envs[0])
                target.load_state_dict(load(PPO_WEIGHT)["model"], strict=True)
                target.eval().requires_grad_(False)
                assert isinstance(target.lstm, torch.nn.LSTM) and isinstance(target.cell, torch.nn.LSTMCell)
            n, T = len(maps), env.max_steps
            observations = np.zeros((n, T + 1, env.width), np.float32)
            observations[:, 0] = env.obs
            sets = {k: np.zeros((n,T,2), np.float32) for k in ("mppi","actor","ppo")}
            sequences = np.zeros((n,T,3,2), np.float32)
            warm_after = np.zeros_like(sequences)
            terms = {k: np.zeros((n,T), bool) for k in ("terminated","truncated","goal","collision","offroad")}
            rewards = np.zeros((n,T), np.float32)
            native = np.zeros_like(rewards)
            decomposition = np.zeros((n,T,5), np.float32)
            on = np.ones(n, dtype=bool)
            trips = Trips(env)
            previous = torch.zeros_like(agent.plan_mean)
            h, c = ppo.zeros(n, target)
            for t in range(T):
                inputs = torch.as_tensor(env.obs, device="cuda")
                first = torch.as_tensor(trips.length == 0, device="cuda")
                seed = SEED + offset * 1000 + t
                torch.manual_seed(seed)
                action, warm, seq, report = planner(inputs, first, previous, True)
                if offset == 0 and t in (0, 1):
                    torch.manual_seed(seed)
                    a0, m0 = plain(inputs, first, previous, True)
                    delta = float((a0 - action).abs().amax())
                    mean_delta = float((m0 - warm).abs().amax())
                    parity.append(dict(t=t, max_action_difference=delta, max_warm_difference=mean_delta))
                    print("Planner readout against uninstrumented graph-disabled planner", parity[-1], flush=True)
                    if delta > 1e-5 or mean_delta > 1e-4:
                        raise RuntimeError("Readout changed the closed-loop decision")
                previous.copy_(warm)
                actions = array(action)
                if not np.array_equal(actions, array(seq[:,0])):
                    raise ValueError("Traced elite first action differs from executed control")
                sets["mppi"][on,t] = actions[on]
                # Mean equals model.pi(...)[1]["mean"] without drawing another Gaussian.
                actor = agent.model._pi(agent.model.encode(inputs, None)).chunk(2, dim=-1)[0].tanh()
                sets["actor"][on,t] = array(actor)[on]
                dist, _, h, c = ppo.infer(target, inputs, h, c)
                sets["ppo"][on,t] = array(dist.mean.tanh())[on]
                warm_after[on,t] = array(warm.transpose(0,1))[on]
                sequences[on,t] = array(seq)[on]
                decomposition[on,t] = array(report)[on]
                nxt, ddr, te, tr = env.step(actions, on)
                observations[on,t+1] = nxt[on]
                rewards[on,t] = ddr[on]
                native[on,t] = env.stats["reward"][on]
                terms["terminated"][on,t] = te[on]
                terms["truncated"][on,t] = tr[on]
                terms["goal"][on,t] = env.stats["reached"][on].astype(bool)
                for code, name in ((1, "collision"), (2, "offroad")):
                    event = env.stats["event"] == code
                    if not np.array_equal(event[on], (env.dense.components[:,env.ix[name+"_reward"]] < 0)[on]):
                        raise ValueError("DDR event and native event disagree")
                    terms[name][on,t] = event[on]
                trips.observe(env, on)
                for lane in np.flatnonzero(on & (te | tr)):
                    row = trips.result(env, lane, te[lane], tr[lane])
                    row["episode_ddr_return"] = float(rewards[lane,:t+1].sum(dtype=np.float64))
                    ref = archived[row["map_id"]]
                    assert (row["scenario_id"],row["target_track_id"],row["start_goal_distance"]) == (
                        ref["scenario_id"],int(ref["target_track_id"]),float(ref["start_goal_distance"]))
                    rows.append(row)
                on &= ~(te | tr)
                if not on.any():break
                mask = torch.as_tensor(on, device="cuda")[:,None]
                h, c = h * mask, c * mask
            if on.any() or not np.array_equal(terms["terminated"],terms["goal"]):
                raise ValueError("Incomplete trip or goal/termination mismatch")
            np.savez_compressed(RAW / f"replay-{offset:03d}.npz", map_id=maps, length=trips.length,
                obs=observations, r_ddr=rewards, r_native=native, plan=sequences, warm_after=warm_after,
                plan_values=decomposition, setup_rng=np.frombuffer(setup_rng,dtype=np.uint8), **sets, **terms)
        finally:
            env.close()
        completed = rows[-GROUP:]
        matches = sum(r["success"] == flags(archived[r["map_id"]]["success"]) for r in completed)
        print(f"Fixed validation {offset+GROUP}/256 | archived success flags agree {matches}/{GROUP}", flush=True)

    rows.sort(key=lambda r: IDS.index(r["map_id"]))
    atomic_csv(ROOT / "replay_scenes.csv", rows)
    comparisons = {}
    for k in ("success","collision_rate","offroad_rate","timeout_rate","episode_length","native_episode_return"):
        mismatch = []
        for r in rows:
            ref = archived[r["map_id"]][k]
            same = (r[k] == flags(ref)) if ref in ("True","False") else abs(r[k]-float(ref)) <= 1e-6
            if not same: mismatch.append(r["map_id"])
        comparisons[k] = dict(matches=len(rows)-len(mismatch), different_maps=mismatch)
    meta = dict(scenes=len(rows), steps=sum(r["episode_length"] for r in rows), horizon=3, gamma=agent.discount,
                seed=SEED, batch=GROUP, cuda_graph_capture=False, reference_check=parity,
                max_selected_score_reconstruction_error=planner.max_reconstruction_error,
                historic_scene_agreement=comparisons, elapsed_seconds=perf_counter()-start,
                current_successes=sum(r["success"] for r in rows), current_clean_outside=sum(
                    r["success"] and not (r["offroad_rate"] or r["collision_rate"]) and r["start_goal_distance"]>=2 for r in rows))
    atomic_json(ROOT / "replay.json", meta)
    print("Finished replay", {k:v for k,v in meta.items() if k!="historic_scene_agreement"}, flush=True)


if __name__ == "__main__":
    main()
