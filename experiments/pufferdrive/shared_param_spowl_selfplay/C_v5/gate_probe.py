"""Real first-action intervention at rejected Safe MPPI decisions."""
import numpy as np


class GateProbe:
    # Freeze the sampling rule before scoring either action in the native simulator.
    def __init__(self, maps):
        self.maps = list(maps)
        self.groups = []
        self.sampled = set()
        self.pending = None

    def collect(self, env, tracked, tick, actor, plan, rejected, prefix_cost, conditioned):
        if tick == 0:
            return
        indices = []
        for i in np.flatnonzero(tracked & rejected):
            slot = env.targets[i]
            if i in self.sampled or env.init_distances[i,slot] < 2:
                continue
            if not np.isfinite(plan[i]).all() or np.linalg.norm(actor[i]-plan[i]) < 1e-5:
                continue
            indices.append(int(i))
        if indices:
            cases = []
            for i in indices:
                slot = env.targets[i]
                cases.append(dict(lane=i, tick=int(tick), track_id=int(env.track_ids[i,slot]),
                                  scenario_id=env.envs[i].scenario_ids[0], map_id=int(env.maps[i]),
                                  prefix_cost_frames=int(prefix_cost[i]),
                                  condition=conditioned[i,slot].tolist(),
                                  fallback_action=actor[i].tolist(), rejected_action=plan[i].tolist()))
            self.sampled.update(indices)
            self.pending = dict(snapshot=env.save(),cases=cases)
            self.groups.append(self.pending)

    def capture_executed_step(self, env, actions, enabled, results):
        if self.pending is None:
            return
        self.pending.update(actions=actions.copy(),enabled=enabled.copy())
        for case in self.pending["cases"]:
            i=case["lane"]
            slot=env.targets[i]
            case["observed_fallback_step"] = dict(ddr=float(results["rewards_ddr"][i,slot]),
                event=int(results["events"][i,slot]),reached=bool(results["reached"][i,slot]))
        self.pending = None

    def score(self, agent, cfg, env_class, seed, condition_mode):
        from C_v4.model import policy_actions
        env = env_class(cfg.drive_validation_dir, len(self.maps), seed, cfg.drive_workers,
                        map_ids=self.maps, evaluation=True, condition_mode=condition_mode)
        try:
            rows = []
            for group in self.groups:
                state = group["snapshot"]
                for case in group["cases"]:
                    i = case["lane"]
                    slot = env.targets[i]
                    arms = {}
                    for name in ("fallback_action","rejected_action"):
                        env.restore(state)
                        if not np.array_equal(env.obs_all, state["obs_all"]):
                            raise ValueError("Gate intervention failed to restore identical inputs")
                        enabled = np.zeros(env.size,dtype=bool)
                        enabled[i] = True
                        active = env.active_mask.astype(bool) & enabled[:,None]
                        total = 0.
                        cost_frames = cost_events = 0
                        prev = int(env.previous_event[i,slot])
                        for t in range(env.max_steps-case["tick"]):
                            if t==0:
                                # Preserve all other lanes' executed actions and RNG sequence on fork.
                                act = group["actions"].copy()
                                act[i,slot] = case[name]
                                o = env.step_all_agents(act, group["enabled"])
                                if name=="fallback_action":
                                    ref = case["observed_fallback_step"]
                                    err = abs(float(o["rewards_ddr"][i,slot])-ref["ddr"])
                                    if err>1e-5 or o["events"][i,slot]!=ref["event"] or o["reached"][i,slot]!=ref["reached"]:
                                        raise RuntimeError(f"Original first action not reproduced on {case['scenario_id']}")
                                    case["replay_reward_error"] = err
                            else:
                                act = np.zeros((*active.shape, 2), np.float32)
                                act[active] = policy_actions(agent,env.actor_observations()[active],deterministic=True)
                                o = env.step_all_agents(act,enabled)
                            total += agent.discount**t * float(o["rewards_ddr"][i,slot])
                            event = int(o["events"][i,slot])
                            cost_frames += int(event!=0)
                            cost_events += int(event!=0 and event!=prev)
                            prev = event
                            if o["terminated"][i,slot] or o["truncated"][i,slot]:
                                success = bool(o["reached"][i,slot])
                                arms[name] = dict(discounted_ddr_v3_return=total, incident_frames=cost_frames,
                                            incident_events=cost_events, success=success,
                                            safe_success=bool(success and cost_frames+case["prefix_cost_frames"]==0),
                                            steps=t+1)
                                break
                        if name not in arms:
                            raise ValueError("Unclosed intervention branch at scene horizon")
                    rows.append(dict(**case,arms=arms))
        finally:
            env.close()
        reward = [r["arms"]["rejected_action"]["discounted_ddr_v3_return"]-
                  r["arms"]["fallback_action"]["discounted_ddr_v3_return"] for r in rows]
        safe = [int(r["arms"]["rejected_action"]["safe_success"])-int(r["arms"]["fallback_action"]["safe_success"])
                for r in rows]
        inc = [r["arms"]["rejected_action"]["incident_events"]-r["arms"]["fallback_action"]["incident_events"]
               for r in rows]
        return dict(sample_rule="First 16 fixed scenes; first post-initial decision on an outside-start, first-life target rejected by ADM with finite alternative and action L2 >= 1e-5.",
                    continuation="Identical native source snapshot, mixed background and deterministic Actor continuation; only step zero target action differs. Native first life ends at goal or native truncation.",
                    discount=float(agent.discount), n=len(rows), n_higher_ddr=sum(x>1e-6 for x in reward),
                    n_higher_ddr_no_added_incident=sum(x>1e-6 and c<=0 for x,c in zip(reward,inc)),
                    safe_rescued=sum(x>0 for x in safe), safe_lost=sum(x<0 for x in safe),
                    mean_delta_discounted_ddr=float(np.mean(reward)) if rows else None,
                    mean_delta_native_incident_events=float(np.mean(inc)) if rows else None, cases=rows)
