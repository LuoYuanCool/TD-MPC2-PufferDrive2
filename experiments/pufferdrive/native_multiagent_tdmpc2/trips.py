"""Target-only trajectories and the driving indicators shared by collection and validation."""
import numpy as np

class Trips:
    def __init__(self, env):
        self.origins = [{} for _ in range(env.size)]
        self.length = np.zeros(env.size, dtype=np.int32)
        self.returns = np.zeros(env.size)
        self.speeds = np.zeros(env.size)
        self.collisions = np.zeros(env.size, dtype=np.int32)
        self.offroad = np.zeros(env.size, dtype=np.int32)
        for slot in range(env.size):
            self.begin(env, slot)

    def begin(self, env, slot):
        # Both official GOAL_RESPAWN and the scene reset return the car to its track start.
        self.origins[slot] = dict(**env.identity(slot), start_goal_distance=float(env.layouts[slot].initial_distance))
        self.length[slot] = self.collisions[slot] = self.offroad[slot] = 0
        self.returns[slot] = self.speeds[slot] = 0.

    def observe(self, env, enabled):
        self.length += enabled
        self.returns += env.stats["reward"] * enabled
        self.speeds += env.stats["speed"] * enabled
        self.collisions += (env.stats["event"] == 1) & enabled
        self.offroad += (env.stats["event"] == 2) & enabled

    def result(self, env, slot, terminated, truncated):
        s = env.stats[slot]
        origin = self.origins[slot]
        success = bool(s["reached"])
        distance = float(s["distance"])
        route = 1. if success else float(np.clip(1.-distance/max(origin["start_goal_distance"], 1e-6), 0., 1.))
        hit, outside = int(self.collisions[slot]), int(self.offroad[slot])
        return dict(**origin, end_goal_distance=distance, starts_inside_goal_radius=origin["start_goal_distance"]<2.,
                    episode_length=int(self.length[slot]), success=success, collision_rate=bool(hit), offroad_rate=bool(outside),
                    timeout_rate=bool(s["time_limit"] and not success), dnf_rate=not (success or hit or outside),
                    episode_reward=float(self.returns[slot]), native_episode_return=float(self.returns[slot]),
                    native_log_return=float(s["native_log_return"]), route_completion=route,
                    average_speed=float(self.speeds[slot]/self.length[slot]), collision_steps=hit, offroad_steps=outside,
                    terminated=bool(terminated), truncated=bool(truncated), outer_map_replacement=bool(env.replaced[slot]))
