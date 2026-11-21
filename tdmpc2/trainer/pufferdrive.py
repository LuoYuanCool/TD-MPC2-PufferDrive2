import dataclasses
from collections import deque
import faulthandler
import json
import math as pymath
from pathlib import Path
import signal
from time import time, perf_counter

import numpy as np
import pynvml
import torch
from tensordict import TensorDict

from common import math
from common.buffer import Buffer
from envs.pufferdrive import ScenarioBatch, reward_parameters
from trainer.pufferdrive_reward_log import RewardStepLog, restore_log_positions, write_validation
from tdmpc2 import TDMPC2
from trainer.pufferdrive_telemetry import GOAL_RADIUS, ExplorationInterval, goal_is_learnable, replay_statistics


class BatchedTDMPC2(TDMPC2):
    """The official single-task MPPI planner with a separate mean per scenario."""

    def __init__(self, cfg, num_envs):
        # Capture the complete official update in one graph. The Inductor planner
        # is independent and uses the same options as the official entry point.
        if cfg.compile:
            original = dataclasses.replace(cfg, compile=False)
            super().__init__(original)
            self.cfg.compile = True
            self._update = CapturedUpdate(self._update, self.device)
        else:
            super().__init__(cfg)
        self.plan_mean = torch.zeros(cfg.horizon, num_envs, cfg.action_dim, device=self.device)
        self.batch_plan = torch.compile(self._plan_batch, mode="reduce-overhead") if cfg.compile else self._plan_batch
        self.plan_start_event = torch.cuda.Event(enable_timing=True)
        self.plan_end_event = torch.cuda.Event(enable_timing=True)
        self.plan_device_ms = 0.0

    @torch.no_grad()
    def _plan_batch(self, obs, first, previous, evaluation):
        cfg = self.cfg
        batch = obs.shape[0]
        z = self.model.encode(obs, None)
        if cfg.num_pi_trajs:
            pi_z = z[:, None, :].expand(-1, cfg.num_pi_trajs, -1)
            prior = []
            for step in range(cfg.horizon):
                pi_action, _ = self.model.pi(pi_z, None)
                prior.append(pi_action)
                if step < cfg.horizon - 1:
                    pi_z = self.model.next(pi_z, pi_action, None)
            pi_actions = torch.stack(prior)
        z = z[:, None, :].expand(-1, cfg.num_samples, -1)

        mean = torch.cat((previous[1:], torch.zeros_like(previous[:1])))
        mean = torch.where(first[None, :, None], 0.0, mean)
        std = torch.full_like(mean, cfg.max_std)
        sample_shape = (cfg.horizon, batch, cfg.num_samples - cfg.num_pi_trajs, cfg.action_dim)
        for _ in range(cfg.iterations):
            noise = torch.randn(sample_shape, device=obs.device)
            sample = (mean[:, :, None] + std[:, :, None] * noise).clamp(-1, 1)
            actions = torch.cat((pi_actions, sample), dim=2) if cfg.num_pi_trajs else sample
            value = self._estimate_value(z, actions, None).squeeze(-1).nan_to_num(0)
            indices = value.topk(cfg.num_elites, dim=1).indices
            elite_value = value.gather(1, indices)
            index = indices[None, :, :, None].expand(cfg.horizon, -1, -1, cfg.action_dim)
            elite_actions = actions.gather(2, index)
            score = (cfg.temperature * (elite_value - elite_value.amax(dim=1, keepdim=True))).exp()
            score = score / score.sum(dim=1, keepdim=True)
            weight = score[None, :, :, None]
            normalizer = weight.sum(dim=2) + 1e-9
            mean = (weight * elite_actions).sum(dim=2) / normalizer
            variance = (weight * (elite_actions - mean[:, :, None]) ** 2).sum(dim=2) / normalizer
            std = variance.sqrt().clamp(cfg.min_std, cfg.max_std)

        index = math.gumbel_softmax_sample(score, dim=1)
        action = elite_actions[0].gather(1, index[:, None, None].expand(-1, 1, cfg.action_dim)).squeeze(1)
        if not evaluation:
            action = action + std[0] * torch.randn_like(action)
        return action.clamp(-1, 1), mean

    @torch.no_grad()
    def act_batch(self, obs, first, evaluation=False, previous=None, active=None, measure_device_time=False):
        previous = self.plan_mean if previous is None else previous
        torch.compiler.cudagraph_mark_step_begin()
        inputs = torch.as_tensor(obs, device=self.device)
        if measure_device_time:
            self.plan_start_event.record()
        if self.cfg.mpc:
            action, mean = self.batch_plan(inputs, torch.as_tensor(first, device=self.device), previous, evaluation)
            previous[:, :active].copy_(mean[:, :active])
        else:
            action, info = self.model.pi(self.model.encode(inputs, None), None)
            if evaluation:
                action = info["mean"]
        if measure_device_time:
            self.plan_end_event.record()
        actions = action.cpu().numpy()
        if measure_device_time:
            self.plan_device_ms = self.plan_start_event.elapsed_time(self.plan_end_event)
        return actions


class CapturedUpdate:
    def __init__(self, update, device):
        self.update = update
        self.stream = torch.cuda.Stream(device=device)
        self.graph = None
        self.warmup = 3
        self.disabled = False

    def __call__(self, obs, action, reward, terminated, task=None):
        tensors = (obs, action, reward, terminated)
        if self.disabled:
            return self.update(*tensors, task)
        if self.warmup:
            self.warmup -= 1
            current = torch.cuda.current_stream()
            self.stream.wait_stream(current)
            with torch.cuda.stream(self.stream):
                metrics = self.update(*tensors, task)
            current.wait_stream(self.stream)
            return metrics
        if self.graph is None:
            self.static = tuple(tensor.clone() for tensor in tensors)
            graph = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(graph, stream=self.stream):
                    self.metrics = self.update(*self.static, task)
            except RuntimeError as exc:
                self.disabled = True
                print(f"CUDA graph capture unavailable for optimizer, continuing with official eager update: {exc}", flush=True)
                return self.update(*tensors, task)
            self.graph = graph
        else:
            for target, tensor in zip(self.static, tensors):
                target.copy_(tensor)
        self.graph.replay()
        return self.metrics


class BatchedReplay(Buffer):
    """Use official TorchRL storage and TD-MPC2 batch formatting with cached episode boundaries."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.episodes = deque()
        self.total_rows = 0
        self.windows = None

    def add(self, td):
        super().add(td)
        self.episodes.append((self.total_rows, len(td)))
        self.total_rows += len(td)
        earliest = self.total_rows - self.capacity
        while self.episodes[0][0] + self.episodes[0][1] <= earliest:
            self.episodes.popleft()
        self.windows = None

    def sampling_ranges(self):
        earliest = max(0, self.total_rows - self.capacity)
        starts, lengths = np.asarray(self.episodes, dtype=np.int64).T
        ends = starts + lengths
        starts = starts.clip(min=earliest)
        choices = ends - starts - self.cfg.horizon
        eligible = choices > 0
        return starts[eligible], choices[eligible]

    def sample_updates(self, count):
        # SliceSampler draws an eligible episode uniformly and then a start uniformly in it.
        sample_length = self.cfg.horizon + 1
        storage = self._buffer._storage
        if self.windows is None:
            starts, choices = self.sampling_ranges()
            starts = torch.as_tensor(starts, device=self._storage_device)
            choices = torch.as_tensor(choices, device=self._storage_device)
            if not len(starts):
                raise RuntimeError("Replay has no complete planning-horizon trajectory")
            self.windows = starts, choices

        starts, choices = self.windows
        shape = (count, self.cfg.batch_size)
        episode = torch.randint(len(starts), shape, device=starts.device)
        offset = (torch.rand(shape, device=starts.device) * choices[episode]).long()
        start = starts[episode] + offset
        indices = (start[:, None] + torch.arange(sample_length, device=starts.device)[None, :, None]) % self.capacity
        return storage.get(indices)

    def restore(self, saved):
        storage_state = saved["buffer"]["_storage"]["_storage"]
        obs = storage_state["obs"][:1]
        sample = TensorDict({key: value[:1] for key, value in storage_state.items() if torch.is_tensor(value)},
                            batch_size=(len(obs),))
        self._buffer = self._init(sample)
        self._buffer._storage._init(sample[0].to(self._storage_device))
        self._buffer.load_state_dict(saved["buffer"])
        self._num_eps = saved["episodes"]
        self.episodes = deque(saved["episode_boundaries"])
        self.total_rows = saved["total_replay_rows"]


def write_jsonl(file, values):
    clean = {}
    for key, value in values.items():
        if hasattr(value, "item"):
            value = value.item()
        clean[key] = None if isinstance(value, float) and not pymath.isfinite(value) else value
    file.write(json.dumps(clean, allow_nan=False) + "\n")


def atomic_save(state, path):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def load_expert_replay(cfg, buffer, episode_file):
    path = Path(cfg.drive_expert_manifest)
    manifest = json.loads(path.read_text())
    if (manifest["drive_adapter_version"] != ScenarioBatch.adapter_version or
        manifest["horizon"] != cfg.horizon or
        Path(manifest["train_map_dir"]).resolve() != Path(cfg.drive_map_dir).resolve()):
        raise ValueError("Expert trajectories must use the same adapter, horizon and training split")
    if not 0 < manifest["episodes"] + manifest["transitions"] <= buffer.capacity:
        raise ValueError("The expert initializer must contain complete episodes fitting in replay")
    transitions = 0
    for name in manifest["shards"]:
        records = torch.load(path.parent / name, map_location="cpu", weights_only=False, mmap=True)
        for metrics, trajectory in records:
            if len(trajectory) < cfg.horizon + 1 or trajectory["terminated"][-1] != 1:
                raise ValueError("Expert replay requires a usable terminal window")
            write_jsonl(episode_file, dict(**metrics, env_steps=0, replay_episode=buffer.num_eps,
                                          experience_source="womd_expert"))
            transitions += len(trajectory) - 1
            buffer.add(trajectory)
    if buffer.num_eps != manifest["episodes"] or transitions != manifest["transitions"]:
        raise RuntimeError("Expert replay totals differ from its manifest")
    print(f"Initialized replay with {buffer.num_eps:,} WOMD episodes and {transitions:,} native transitions", flush=True)


def validation_ids(cfg):
    source = getattr(cfg, "drive_validation_ids", None)
    if source:
        values = json.loads(Path(source).read_text())
        if (len(values) != cfg.drive_eval_scenarios or len(set(values)) != len(values)
                or not all(0 <= v < cfg.drive_num_maps for v in values)):
            raise ValueError("Invalid fixed driving validation map list")
        return values
    return np.random.default_rng(cfg.drive_eval_seed).choice(
        cfg.drive_num_maps, cfg.drive_eval_scenarios, replace=False,
    ).tolist()


def evaluate(policy, cfg, ids, *, record_actions=False):
    results = []
    if not ids:
        raise ValueError("Evaluation requires at least one validation scene")
    batch_size = min(cfg.drive_envs, len(ids))
    batch = ScenarioBatch(cfg.drive_validation_dir, cfg.drive_num_maps, batch_size, cfg.drive_eval_seed, cfg.drive_workers,
                          ddr_params=reward_parameters(cfg))
    try:
        for offset in range(0, len(ids), batch_size):
            map_ids = ids[offset:offset + batch_size]
            for slot, map_id in enumerate(map_ids):
                batch.reset_slot(slot, map_id)
            selected = np.arange(batch_size) < len(map_ids)
            returns = np.zeros(batch_size)
            first = np.ones(batch_size, dtype=bool)
            planning_seconds = 0.0
            decisions = 0
            group_results = []
            actions = np.empty((batch.max_episode_steps, batch_size, 2), dtype=np.float32) if record_actions else None
            if offset == 0:
                policy(batch.obs, first)  # Compile/capture before recording latency; no scene is stepped.
            for step in range(batch.max_episode_steps):
                start = perf_counter()
                action = policy(batch.obs, first)
                planning_seconds += perf_counter() - start
                decisions += int(selected.sum())
                first[:] = False
                _, rewards, terminated, truncated = batch.step(action, selected=selected)
                if actions is not None:
                    actions[step] = batch.executed_actions
                returns += rewards if batch.components is None else batch.components[:, batch.reward_columns.index("native_reward")]
                ended = terminated | truncated
                for slot in np.flatnonzero(ended):
                    row = dict(**batch.metrics(slot), map_id=map_ids[slot], episode_reward=returns[slot],
                               episode_length=step + 1, terminated=bool(terminated[slot]), truncated=bool(truncated[slot]))
                    row["learnable_goal"] = goal_is_learnable(row, getattr(cfg, "horizon", 3))
                    row["clean_goal"] = row["learnable_goal"] and not (row["collision_rate"] or row["offroad_rate"])
                    row["starts_inside_goal_radius"] = row["start_goal_distance"] < GOAL_RADIUS
                    if actions is not None:
                        row["actions"] = actions[:step + 1, slot].tolist()
                    group_results.append(row)
                selected &= ~ended
                if not selected.any():
                    break
            if len(group_results) != len(map_ids):
                raise RuntimeError("A validation scene did not finish within the native episode limit")
            for result in group_results:
                result["batched_inference_ms"] = planning_seconds * 1000.0 / (step + 1)
                result["amortized_inference_ms"] = planning_seconds * 1000.0 / ((step + 1) * batch_size)
                result["inference_ms_per_executed_action"] = planning_seconds * 1000.0 / decisions
            results.extend(group_results)
    finally:
        batch.close()
    return results


def summary(rows):
    return {k: float(np.mean([row[k] for row in rows])) for k in rows[0] if k not in {"scenario_id", "map_id", "actions"}}


def evaluate_agent(agent, cfg, ids, *, record_actions=False):
    previous = torch.zeros_like(agent.plan_mean[:, :min(len(ids), cfg.drive_envs)])
    with torch.random.fork_rng(devices=[agent.device.index]):
        torch.manual_seed(cfg.drive_eval_seed)
        return evaluate(lambda obs, first: agent.act_batch(obs, first, True, previous), cfg, ids, record_actions=record_actions)


def train(cfg):
    faulthandler.register(signal.SIGUSR2, all_threads=False)
    root = Path(cfg.drive_output)
    version = ScenarioBatch.adapter_version
    if cfg.get("drive_adapter_version") != version:
        raise ValueError(f"Use an independent experiment with drive_adapter_version={version}")
    label = f"tdmpc2-seed-{cfg.seed}"
    config_path = root / "configs" / f"{label}.json"
    resolved = json.loads(json.dumps(dataclasses.asdict(cfg), default=str))
    if config_path.exists() and json.loads(config_path.read_text()) != resolved:
        raise ValueError(f"Experiment configuration differs from the existing run at {config_path}")
    config_path.write_text(json.dumps(resolved, indent=2) + "\n")
    checkpoints = root / "checkpoints" / label
    checkpoints.mkdir(exist_ok=True)
    final = checkpoints / "final.pt"
    if final.exists() and (root / "evaluations" / f"{label}.json").exists():
        return

    ddr_params = reward_parameters(cfg)
    reward_mode = getattr(cfg, "drive_reward_mode", "native")
    reward_tag = {"drive_reward_mode": reward_mode} if ddr_params is not None else {}
    milestones = tuple(getattr(cfg, "drive_eval_steps", ()))
    if milestones and (tuple(sorted(set(milestones))) != milestones or milestones[0] <= 0 or milestones[-1] != cfg.steps):
        raise ValueError("Driving evaluation steps must increase to the complete training budget")
    if ddr_params is not None:
        saved_params = root / "configs" / "ddr-v1-used.json"
        if saved_params.exists() and json.loads(saved_params.read_text()) != ddr_params:
            raise ValueError("DDR reward parameters differ from this experiment")
        saved_params.write_text(json.dumps(ddr_params, indent=2) + "\n")
    env = ScenarioBatch(cfg.drive_map_dir, cfg.drive_num_maps, cfg.drive_envs, cfg.seed, cfg.drive_workers,
                        ddr_params=ddr_params)
    agent = BatchedTDMPC2(cfg, cfg.drive_envs)
    buffer = BatchedReplay(cfg)
    replay_path = checkpoints / "resume.pt"
    step, updates, elapsed = 0, 0, 0.0
    lanes = None
    log_offsets = {}
    expert_manifest = cfg.get("drive_expert_manifest")
    telemetry = ExplorationInterval() if cfg.get("drive_exploration_metrics", False) or expert_manifest else None
    if replay_path.exists():
        saved = torch.load(replay_path, map_location="cpu", mmap=True, weights_only=False)
        if saved.get("drive_adapter_version") != version:
            raise ValueError("Replay checkpoint belongs to a different PufferDrive adapter")
        if saved.get("drive_reward_mode", "native") != reward_mode:
            raise ValueError("Saved replay uses a different driving reward")
        log_offsets = saved.get("ddr_log_positions", {})
        agent.load(saved)
        agent.optim.load_state_dict(saved["optimizer"])
        agent.pi_optim.load_state_dict(saved["policy_optimizer"])
        agent.scale.load_state_dict(saved["scale"])
        buffer.restore(saved)
        step, updates, elapsed = saved["step"], saved["updates"], saved["elapsed"]
        torch.set_rng_state(saved["torch_rng"])
        torch.cuda.set_rng_state(saved["cuda_rng"])
        env.rng.bit_generator.state = saved["environment_rng"]
        lanes = saved.get("lanes")
        del saved
        print(f"Resuming {label} at {step:,} environment steps", flush=True)

    print(f"{label} | {agent.model.total_params:,} trainable parameters | {cfg.steps:,} environment steps", flush=True)
    start = perf_counter() - elapsed
    eval_ids = validation_ids(cfg)
    (root / "configs" / "validation-map-ids.json").write_text(json.dumps(eval_ids, indent=2) + "\n")
    metrics_file = (root / "logs" / f"{label}.jsonl").open("a", buffering=1)
    episode_file = (root / "logs" / f"{label}-episodes.jsonl").open("a", buffering=1)
    eval_file = (root / "evaluations" / f"{label}-learning.jsonl").open("a", buffering=1)
    logs = dict(metrics=metrics_file, episodes=episode_file, evaluation=eval_file)
    reward_log = None
    if ddr_params is not None:
        restore_log_positions(logs, log_offsets)
        reward_log = RewardStepLog(root, env, step)
        native_index = env.reward_columns.index("native_reward")
    if not step and expert_manifest:
        load_expert_replay(cfg, buffer, episode_file)
    pynvml.nvmlInit()
    gpu = pynvml.nvmlDeviceGetHandleByIndex(cfg.drive_gpu_index)

    size, length = cfg.drive_envs, env.max_episode_steps
    observations = np.empty((size, length + 1, *env.observation_space.shape), dtype=np.float32)
    actions = np.full((size, length + 1, 2), np.nan, dtype=np.float32)
    rewards = np.full((size, length + 1), np.nan, dtype=np.float32)
    native_rewards = np.full_like(rewards, np.nan) if ddr_params is not None else None
    terminations = np.full_like(rewards, np.nan)
    truncations = np.zeros_like(rewards, dtype=bool)
    events = np.zeros_like(rewards, dtype=np.uint8)
    positions = np.zeros(size, dtype=np.int32)
    observations[:, 0] = env.reset(None if lanes is None else lanes["maps"])
    if lanes is not None:
        agent.plan_mean.copy_(lanes["plan_mean"])
        positions[:] = lanes["positions"]
        actions[:] = lanes["actions"]
        for index in range(1, int(positions.max()) + 1):
            selected = positions >= index
            obs, reward, terminated, truncated = env.step(actions[:, index], selected=selected)
            if (terminated | truncated).any():
                raise RuntimeError("A saved in-flight scenario ended during checkpoint restoration")
            observations[selected, index] = obs[selected]
            rewards[selected, index] = reward[selected]
            if native_rewards is not None:
                native_rewards[selected, index] = env.components[selected, native_index]
            terminations[selected, index] = terminated[selected]
            truncations[selected, index] = truncated[selected]
            events[selected, index] = env.event[selected]
        del lanes
    recent_time, recent_step = perf_counter(), step
    plan_seconds = 0.0
    plan_device_ms = 0.0
    plan_calls = 0
    environment_seconds = learning_seconds = 0.0
    last_info = {}
    checkpoint_requested = False

    def request_checkpoint(signum, frame):
        nonlocal checkpoint_requested
        checkpoint_requested = True

    signal.signal(signal.SIGUSR1, request_checkpoint)

    while step < cfg.steps:
        before = step
        eval_at = next(v for v in milestones if v > step) if milestones else (step // cfg.eval_freq + 1) * cfg.eval_freq
        save_at = (step // cfg.drive_checkpoint_freq + 1) * cfg.drive_checkpoint_freq
        active = min(size, cfg.steps - step, eval_at - step, save_at - step)
        if step < cfg.seed_steps:
            active = min(active, 8, cfg.seed_steps - step)
            action = env.rand_act()
        else:
            plan_start = perf_counter()
            action = agent.act_batch(env.obs, positions == 0, active=active, measure_device_time=True)
            plan_device_ms += agent.plan_device_ms
            plan_seconds += perf_counter() - plan_start
            plan_calls += 1

        environment_start = perf_counter()
        obs, reward, terminated, truncated = env.step(action, active)
        indices = np.arange(active)
        positions[:active] += 1
        position = positions[:active]
        observations[indices, position] = obs
        actions[indices, position] = env.executed_actions[:active]
        rewards[indices, position] = reward
        if reward_log is not None:
            reward_log.add(env.components[:active])
            native_rewards[indices, position] = env.components[:active, native_index]
        terminations[indices, position] = terminated
        truncations[indices, position] = truncated
        if telemetry is not None:
            events[indices, position] = env.event[:active]
            telemetry.add_steps(env.executed_actions[:active], reward, env.event[:active], obs)
        step += active
        for i in np.flatnonzero(terminated | truncated):
            end = positions[i] + 1
            stats = env.metrics(i)
            row = dict(**stats, env_steps=step, map_id=int(env.maps[i]), replay_episode=buffer.num_eps,
                       episode_reward=float(rewards[i, 1:end].sum()), episode_length=end - 1,
                       terminated=bool(terminated[i]), truncated=bool(truncated[i]))
            write_jsonl(episode_file, row)
            experience = {
                "obs": torch.from_numpy(observations[i, :end].copy()),
                "action": torch.from_numpy(actions[i, :end].copy()),
                "reward": torch.from_numpy(rewards[i, :end].copy()),
                "terminated": torch.from_numpy(terminations[i, :end].copy()),
                "truncated": torch.from_numpy(truncations[i, :end].copy()),
            }
            if native_rewards is not None:
                experience["native_reward"] = torch.from_numpy(native_rewards[i, :end].copy())
            if telemetry is not None:
                telemetry.episodes.append(row)
                experience["event"] = torch.from_numpy(events[i, :end].copy())
                experience["initial_goal_distance"] = torch.full((end,), row["start_goal_distance"], dtype=torch.float32)
                clean = not (row["collision_rate"] or row["offroad_rate"])
                experience["clean_goal"] = torch.full((end,), clean, dtype=torch.bool)
            buffer.add(TensorDict(experience, batch_size=(end,)))
            observations[i, 0] = env.reset_slot(i)
            positions[i] = 0
        environment_seconds += perf_counter() - environment_start

        if step >= cfg.seed_steps:
            learning_start = perf_counter()
            while updates < step:
                count = min(32, step - updates)
                batches = buffer.sample_updates(count)
                for batch in batches.unbind(0):
                    data = buffer._prepare_batch(batch)
                    torch.compiler.cudagraph_mark_step_begin()
                    last_info = agent._update(*data)
                    updates += 1
            learning_seconds += perf_counter() - learning_start

        now = perf_counter()
        if now - recent_time >= 10 or step == cfg.steps or before < cfg.seed_steps <= step:
            seconds = now - recent_time
            stats = dict(env_steps=step, updates=updates, elapsed_seconds=now-start,
                         sps=(step-recent_step) / seconds, gpu_utilization=pynvml.nvmlDeviceGetUtilizationRates(gpu).gpu,
                         policy_return_wall_ms=1000 * plan_seconds / max(plan_calls, 1),
                         planning_batch_ms=plan_device_ms / max(plan_calls, 1),
                         planning_amortized_ms=plan_device_ms / max(plan_calls * size, 1),
                         environment_seconds=environment_seconds, learning_seconds=learning_seconds)
            if telemetry is not None:
                stats.update(telemetry.collect(cfg.horizon), **replay_statistics(buffer))
            if reward_log is not None:
                stats.update(reward_log.collect())
            write_jsonl(metrics_file, dict(stats, **last_info))
            print(f"{label} {step:,}/{cfg.steps:,} | {stats['sps']:.1f} SPS | {updates:,} updates | "
                  f"MPC {stats['planning_batch_ms']:.2f} ms/batch | GPU {stats['gpu_utilization']}%", flush=True)
            recent_time, recent_step = now, step
            plan_seconds, plan_device_ms, plan_calls = 0.0, 0.0, 0
            environment_seconds = learning_seconds = 0.0

        if step == eval_at and step < cfg.steps:
            count = min(cfg.eval_episodes, len(eval_ids))
            rows = evaluate_agent(agent, cfg, eval_ids[:count])
            if milestones:
                write_validation(root / "evaluations" / f"step-{step:08d}.json", step, rows, reward_mode)
            write_jsonl(eval_file, dict(env_steps=step, scenarios=count, **summary(rows)))
            if telemetry is not None:
                print(f"Validation {step:,}: {len(rows)} scenes | {sum(row['success'] for row in rows):g} goals | "
                      f"{sum(row['clean_goal'] for row in rows)} clean goals from outside the goal radius", flush=True)

        if step == save_at or step == cfg.steps or (milestones and step == eval_at) or (checkpoint_requested and updates):
            saved_logs = {}
            if reward_log is not None:
                reward_log.sync()
                for file in logs.values():
                    file.flush()
                saved_logs = {"ddr_log_positions": {key: file.tell() for key, file in logs.items()}}
            atomic_save(dict(model=agent.model.state_dict(), step=step, drive_adapter_version=version, **reward_tag),
                        checkpoints / f"step-{step:08d}.pt")
            in_flight = dict(maps=env.maps.copy(), positions=positions.copy(), actions=actions.copy(),
                             plan_mean=agent.plan_mean.cpu()) if telemetry is not None else None
            atomic_save(dict(model=agent.model.state_dict(), optimizer=agent.optim.state_dict(),
                             policy_optimizer=agent.pi_optim.state_dict(), scale=agent.scale.state_dict(),
                             step=step, updates=updates, elapsed=perf_counter()-start, episodes=buffer.num_eps,
                             buffer=buffer._buffer.state_dict(), episode_boundaries=list(buffer.episodes),
                             total_replay_rows=buffer.total_rows, drive_adapter_version=version, torch_rng=torch.get_rng_state(),
                             cuda_rng=torch.cuda.get_rng_state(), environment_rng=env.rng.bit_generator.state, lanes=in_flight, **saved_logs, **reward_tag), replay_path)
            print(f"Saved {label} checkpoint at {step:,} environment steps", flush=True)
            checkpoint_requested = False

    env.close()
    if reward_log is not None:
        reward_log.file.close()
    atomic_save(dict(model=agent.model.state_dict(), step=step, updates=updates,
                     elapsed_seconds=perf_counter()-start, training_end_unix=time(), drive_adapter_version=version, **reward_tag), final)
    rows = evaluate_agent(agent, cfg, eval_ids, record_actions=telemetry is not None)
    if milestones:
        write_validation(root / "evaluations" / f"step-{step:08d}.json", step, rows, reward_mode)
    result = dict(seed=cfg.seed, env_steps=step, episodes=len(rows), drive_adapter_version=version, **reward_tag,
                  metrics=summary(rows), scenarios=rows)
    target = root / "evaluations" / f"{label}.json"
    pending = target.with_suffix(".tmp")
    pending.write_text(json.dumps(result, indent=2) + "\n")
    pending.replace(target)
    write_jsonl(eval_file, dict(env_steps=step, scenarios=len(rows), **result["metrics"]))
    print(f"Completed {label}: {result['metrics']}", flush=True)
