"""Collect on-policy native SDC transitions and bootstrap timeouts before resetting."""

import numpy as np
import torch

from policy import draw, log_probability
from protocol import ScenarioBatch


class Collector:
    def __init__(self, cfg, native, saved=None):
        self.env = ScenarioBatch(
            native["drive_map_dir"],
            native["drive_num_maps"],
            cfg["train_envs"],
            cfg["seed"],
            cfg["train_workers"],
        )
        e = self.env
        if (
            e.adapter_version != native["drive_adapter_version"]
            or e.observation_space.shape != (1121,)
            or e.action_space.shape != (2,)
            or e.ddr_params is not None
            or e.components is not None
            or not np.all(e.action_space.low == -1)
            or not np.all(e.action_space.high == 1)
        ):
            raise ValueError("Unexpected native SDC adapter, observation, action space, or reward mode")
        self.lengths = np.zeros(e.size, dtype=np.int64)
        self.inflight = np.zeros((e.size, e.max_episode_steps, 2), dtype=np.float32)
        self.episode_returns = np.zeros(e.size, dtype=np.float64)
        self.audit = {
            "training_transitions": 0,
            "native_episodes_checked": 0,
            "training_arrivals": 0,
            "max_native_return_error": 0.0,
            "action_min": [1.0, 1.0],
            "action_max": [-1.0, -1.0],
        }
        if saved is None:
            e.reset()
        else:
            self.restore(saved)

    def state(self):
        return {
            "maps": self.env.maps.copy(),
            "rng": self.env.rng.bit_generator.state,
            "actions": self.inflight,
            "lengths": self.lengths,
            "observation": self.env.obs.copy(),
            "episode_returns": self.episode_returns,
            "audit": self.audit,
        }

    def restore(self, saved):
        env = self.env
        env.reset(saved["maps"])
        self.inflight[:] = saved["actions"]
        self.lengths[:] = saved["lengths"]
        for t in range(int(self.lengths.max())):
            _, reward, terminated, truncated = env.step(self.inflight[:, t], selected=self.lengths > t)
            if (terminated | truncated).any():
                raise ValueError("A restored in-flight native scene ended early")
            self.episode_returns += reward
        if not np.array_equal(env.obs, saved["observation"]) or not np.array_equal(
            self.episode_returns, saved["episode_returns"]
        ):
            raise ValueError("Restored native state differs from the checkpoint")
        self.audit = saved["audit"]
        env.rng.bit_generator.state = saved["rng"]

    @torch.no_grad()
    def collect(self, model, horizon, cfg):
        env, n = self.env, self.env.size
        device = next(model.parameters()).device
        obs = torch.empty((horizon, n, 1121), device=device)
        controls = torch.empty((horizon, n, 2), device=device)
        value = torch.empty((horizon, n), device=device)
        old_logp = torch.empty_like(value)
        rewards = np.empty((horizon, n), dtype=np.float32)
        terminated = np.empty((horizon, n), dtype=bool)
        truncated = np.empty_like(terminated)
        timeout_obs = []
        slots = np.arange(n)
        for t in range(horizon):
            obs[t].copy_(torch.from_numpy(env.obs))
            mean, log_std, value[t] = model(obs[t])
            u = draw(mean, log_std)
            controls[t] = u
            old_logp[t] = log_probability(mean, log_std, u)
            action = u.tanh().cpu().numpy()
            following, rewards[t], terminated[t], truncated[t] = env.step(action)
            if (
                not np.array_equal(action, env.executed_actions)
                or not np.isfinite(rewards[t]).all()
                or not np.isfinite(following).all()
            ):
                raise ValueError("Invalid native transition or executed action mapping")
            self.audit["action_min"] = np.minimum(self.audit["action_min"], action.min(axis=0)).tolist()
            self.audit["action_max"] = np.maximum(self.audit["action_max"], action.max(axis=0)).tolist()
            if truncated[t].any():
                timeout_obs.append(following[truncated[t]].copy())
            self.inflight[slots, self.lengths] = env.executed_actions
            self.lengths += 1
            self.episode_returns += rewards[t]
            for i in np.flatnonzero(terminated[t] | truncated[t]):
                metrics = env.metrics(i)
                native = metrics["native_episode_return"]
                diff = abs(self.episode_returns[i] - native)
                if not np.isclose(self.episode_returns[i], native, rtol=2e-5, atol=2e-4):
                    raise ValueError(f"Native reward sum mismatch on training map {env.maps[i]}")
                self.audit["native_episodes_checked"] += 1
                self.audit["training_arrivals"] += int(metrics["success"])
                self.audit["max_native_return_error"] = max(
                    self.audit["max_native_return_error"], float(diff)
                )
                self.episode_returns[i] = 0
                self.lengths[i] = 0
                env.reset_slot(i)
            self.audit["training_transitions"] += n

        # The tail value for an unfinished rollout is V(last_obs). For a timeout,
        # substitute V(terminal_obs) from the original scene, before reset.
        tail = model.value(torch.as_tensor(env.obs, device=device))
        next_value = torch.cat([value[1:], tail[None]])
        if timeout_obs:
            terminal_obs = torch.as_tensor(np.concatenate(timeout_obs), device=device)
            next_value[torch.as_tensor(truncated, device=device)] = model.value(terminal_obs)
        term = torch.as_tensor(terminated, device=device)
        delta = (
            torch.as_tensor(rewards, device=device) + cfg["gamma"] * next_value.masked_fill(term, 0) - value
        )
        carry = torch.as_tensor(~(terminated | truncated), device=device) * (cfg["gamma"] * cfg["gae_lambda"])
        advantage = torch.empty_like(value)
        gae = torch.zeros_like(tail)
        for t in reversed(range(horizon)):
            gae = delta[t] + carry[t] * gae
            advantage[t] = gae
        batch = tuple(x.flatten(0, 1) for x in (obs, controls, old_logp, value, advantage, advantage + value))
        stats = {
            "rollout_native_reward_mean": float(rewards.mean(dtype=np.float64)),
            "rollout_terminated": int(terminated.sum()),
            "rollout_truncated": int(truncated.sum()),
        }
        return batch, stats
