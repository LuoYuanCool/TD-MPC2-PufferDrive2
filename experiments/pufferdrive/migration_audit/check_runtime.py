import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from omegaconf import OmegaConf
from tensordict import TensorDict
import torch

from check_womd import read_tracks
from envs import make_env
from envs.pufferdrive import ScenarioBatch, native
from trainer.pufferdrive import BatchedReplay, BatchedTDMPC2, CapturedUpdate, evaluate


def partner_rows(obs):
    start = native.EGO_FEATURES
    end = start + native.PARTNER_ROWS * native.PARTNER_FEATURES
    return obs[start:end].reshape(native.PARTNER_ROWS, native.PARTNER_FEATURES)


def check_observation(obs, state, tracks, sdc):
    assert obs.shape == (1121,) and obs.dtype == np.float32 and np.isfinite(obs).all()
    ego, *traffic = state["actors"]
    heading = ego["heading"]
    local = np.array([[np.cos(heading), np.sin(heading)], [-np.sin(heading), np.cos(heading)]])
    world_goal = tracks[sdc]["goal"][:2]
    np.testing.assert_allclose(obs[:2], local @ (world_goal - state["world_mean"] - ego["position"]) * .005, atol=3e-6)
    expected = []
    for actor in traffic:
        delta = np.subtract(actor["position"], ego["position"])
        if not actor["valid"] or np.dot(delta, delta) > 2500:
            continue
        angle = actor["heading"] - heading
        direction = np.dot(actor["velocity"], [np.cos(actor["heading"]), np.sin(actor["heading"])])
        speed = np.copysign(np.linalg.norm(actor["velocity"]), direction)
        width, length, _ = tracks[actor["index"]]["dimensions"]
        expected.append([*(local @ delta * .02), width / 15, length / 30, np.cos(angle), np.sin(angle), speed / 100])
    partners = partner_rows(obs)
    count = min(len(expected), len(partners))
    if count:
        np.testing.assert_allclose(partners[:count], expected[:count], atol=4e-6)
    assert not partners[count:].any()


def check_traffic(data, examples, legacy_directory):
    map_id = examples["late_and_returning_traffic"]
    scenario, sdc, tracks = read_tracks(data / f"map_{map_id:03d}.bin")
    batch = ScenarioBatch(data, 10000, 1, 7)
    initial = batch.reset([map_id]).copy()
    present = tracks["valid"].any(axis=1)
    present[sdc] = False
    selected_tracks = set(np.flatnonzero(present))
    seen = set()
    absent_after_seen = set()
    returned = set()
    late = set()
    rewards = []
    assert len(selected_tracks) > 31
    for t in range(91):
        state = batch.snapshot(0)
        assert state["sdc_index"] == sdc == state["actors"][0]["index"] and state["timestep"] == t
        assert {actor["index"] for actor in state["actors"][1:]} == selected_tracks
        for actor in state["actors"][1:]:
            index = actor["index"]
            record = tracks[index]
            assert actor["id"] == record["id"] and actor["valid"] == record["valid"][t]
            if actor["valid"]:
                if index not in seen and t > 0:
                    late.add(index)
                if index in absent_after_seen:
                    returned.add(index)
                seen.add(index)
                np.testing.assert_allclose(np.add(actor["position"], state["world_mean"]), [record["x"][t], record["y"][t]], atol=.002)
                np.testing.assert_array_equal(actor["velocity"], [record["vx"][t], record["vy"][t]])
                assert actor["heading"] == record["heading"][t]
            elif index in seen:
                absent_after_seen.add(index)
        check_observation(batch.obs[0], state, tracks, sdc)
        if t == 90:
            break
        brake = np.clip(-float(batch.obs[0, 2]) * 100 / .4, -1, 1)
        _, reward, term, trunc = batch.step([[brake, 0]])
        rewards.append(float(reward[0]))
        assert not term[0] and bool(trunc[0]) == (t == 89)
    assert late and returned and not np.array_equal(batch.obs, initial)
    final = batch.obs.copy()
    metrics = batch.metrics(0)
    assert metrics["scenario_id"] == scenario and metrics["success"] == 0
    assert abs(metrics["native_episode_return"] - sum(rewards)) < .0002
    assert abs(sum(metrics[f"reward_{kind}_total"] for kind in ("goal", "collision", "offroad", "jerk")) - sum(rewards)) < .0002
    try:
        batch.step([[0, 0]])
    except RuntimeError as exc:
        assert "Reset completed SDC scenario" in str(exc)
    else:
        raise AssertionError("A completed scene allowed an extra action")
    _, reward, term, trunc = batch.step([[0, 0]], selected=[False])
    assert not (reward[0] or term[0] or trunc[0])
    np.testing.assert_array_equal(batch.obs, final)
    batch.reset_slot(0, examples["early_success"])
    _, reward, term, trunc = batch.step([[0, 0]])
    assert term[0] and not trunc[0] and reward[0] == batch.metrics(0)["success"] == 1
    assert batch.snapshot(0)["timestep"] == 1

    spec = importlib.util.spec_from_file_location("legacy._pufferdrive_sdc", next(legacy_directory.glob("*.so")))
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    moving_map = examples["moving_traffic"]
    handle = old.open_scenario(str(data / f"map_{moving_map:03d}.bin"))
    before = old.observation(handle)
    after = np.zeros((1, 1121), dtype=np.float32)
    action = np.zeros((1, 2), dtype=np.float32)
    old.step_many([handle], action, after, np.zeros(1, np.float32), np.zeros(1, bool), np.zeros(1, bool), 1, 1)
    assert not partner_rows(before)[:, 6].any() and not partner_rows(after[0])[:, 6].any()
    assert not np.array_equal(partner_rows(before)[:, :2], partner_rows(after[0])[:, :2])
    batch.reset_slot(0, moving_map)
    speed = float(np.max(np.abs(partner_rows(batch.obs[0])[:, 6])) * 100)
    assert speed > .5
    print(json.dumps(dict(scene=map_id, sdc_track_index=sdc, background_actors=len(selected_tracks),
                          late_entrants=len(late), returning_actors=len(returned), matched_frames=91,
                          moving_scene=moving_map, new_observed_neighbor_max_mps=speed, old_observed_neighbor_max_mps=0,
                          timeout_step=90, timeout_episode_return=sum(rewards), early_goal_step=1)))


def check_controls(data, examples):
    batch = ScenarioBatch(data, 10000, 5, 9, workers=2)
    map_id = examples["moving_traffic"]
    obs = batch.reset([map_id] * 5).copy()
    initial = batch.snapshot(0)["actors"][0]
    actions = torch.tensor([[-2, 0], [0, 0], [2, 0], [0, -.25], [0, .25]], device="cuda")
    next_obs, _, term, trunc = batch.step(actions)
    assert not (term | trunc).any()
    delta_speed = (next_obs[:3, 2] - obs[:3, 2]) * 100
    np.testing.assert_allclose(delta_speed, [-.4, 0, .4], atol=1e-5)
    np.testing.assert_array_equal(batch.executed_actions[:3, 0], [-1, 0, 1])
    changes = []
    for slot in range(5):
        state = batch.snapshot(slot)
        assert state["timestep"] == 1
        actor = state["actors"][0]
        changes.append(float(np.angle(np.exp(1j * (actor["heading"] - initial["heading"])))))
        np.testing.assert_allclose(np.subtract(actor["position"], initial["position"]), np.multiply(actor["velocity"], .1), atol=2e-5)
    assert changes[3] < 0 < changes[4] and changes[1] == 0
    cfg = OmegaConf.create(dict(task="pufferdrive-sdc", obs="state", multitask=False, seed=1,
                                drive_map_dir=str(data), drive_num_maps=10000))
    env = make_env(cfg)
    single = env.reset()
    assert single.shape == (1121,) and single.dtype == torch.float32
    single, reward, done, info = env.step(torch.zeros(2, device="cuda", requires_grad=True))
    assert single.dtype == reward.dtype == info["terminated"].dtype == torch.float32
    assert isinstance(done, bool) and cfg.action_dim == 2 and cfg.episode_length == 90
    env.close()
    eval_cfg = SimpleNamespace(drive_envs=2, drive_validation_dir=data, drive_num_maps=10000, drive_eval_seed=7, drive_workers=2)
    ids = [examples["early_success"], map_id, examples["late_and_returning_traffic"]]
    rows = evaluate(lambda obs, first: np.zeros((len(obs), 2), dtype=np.float32), eval_cfg, ids)
    assert sorted(row["map_id"] for row in rows) == sorted(ids)
    print(json.dumps(dict(speed_delta_mps=delta_speed.tolist(), steering_delta_rad=changes[3:],
                          observation_shape=list(single.shape), eval_with_partial_batch=len(rows))))
    return obs


def check_replay():
    replay = BatchedReplay(SimpleNamespace(buffer_size=13, steps=1000, batch_size=16, horizon=3, multitask=False))
    for episode in range(5):
        idx = torch.arange(5, dtype=torch.float32)
        ended = (idx == 4).float()
        replay.add(TensorDict(dict(obs=torch.stack((torch.full_like(idx, episode), idx), 1), action=idx[:, None],
                                   reward=idx, terminated=ended * (episode % 2), truncated=(ended * (1 - episode % 2)).bool()),
                              batch_size=(5,)))
    draws = 8
    for batch in replay.sample_updates(draws).unbind(0):
        obs, action, reward, term, _ = replay._prepare_batch(batch)
        assert torch.equal(obs[..., 0], obs[0:1, ..., 0].expand_as(obs[..., 0]))
        assert (obs[0, :, 0] >= 2).all() and (obs[1:, :, 1] - obs[:-1, :, 1] == 1).all()
        assert torch.equal(action[..., 0], obs[1:, :, 1]) and torch.equal(reward, action)
        assert torch.equal(term[..., 0].bool(), (obs[1:, :, 1] == 4) & (obs[1:, :, 0] == 3))
        assert not (batch["truncated"][1:] & term[..., 0].bool()).any()
    print(json.dumps(dict(replay_windows=draws * replay.cfg.batch_size, horizon=3, crossed_episode_boundaries=0)))


def check_model(cfg, observation):
    cfg.update(compile=False, batch_size=8)
    cfg = SimpleNamespace(**cfg)
    agent = BatchedTDMPC2(cfg, 2)
    model = agent.model
    obs = torch.from_numpy(observation[:2]).to(agent.device)
    with torch.no_grad():
        z = model.encode(obs, None)
        action, info = model.pi(z, None)
        predicted = model.next(z, action, None)
        torch.testing.assert_close(z.reshape(2, -1, cfg.simnorm_dim).sum(-1), torch.ones((2, 64), device=agent.device))
        assert z.shape == predicted.shape == (2, 512)
        assert model.Q(z, action, None, return_type="all").shape == (5, 2, 101)
        assert model.reward(z, action, None).shape == (2, 101) and torch.isfinite(info["entropy"]).all()
        assert action.abs().max() <= 1
        torch.manual_seed(13)
        single = agent._plan(obs[:1], t0=True, eval_mode=True)
        torch.manual_seed(13)
        batched, mean = agent._plan_batch(obs[:1], torch.ones(1, dtype=torch.bool, device=agent.device),
                                          torch.ones_like(agent.plan_mean[:, :1]), True)
        torch.testing.assert_close(batched[0], single, atol=.0001, rtol=0)
        torch.testing.assert_close(mean[:, 0], agent._prev_mean, atol=.0001, rtol=0)
        torch.manual_seed(17)
        with_history, _ = agent._plan_batch(obs, torch.tensor([True, False], device=agent.device),
                                             torch.ones_like(agent.plan_mean), False)
        torch.manual_seed(17)
        without_history, _ = agent._plan_batch(obs, torch.tensor([True, False], device=agent.device),
                                                torch.zeros_like(agent.plan_mean), False)
        torch.testing.assert_close(with_history[0], without_history[0])
        assert not torch.equal(with_history[1], without_history[1])

    batch_obs = obs.repeat(cfg.horizon + 1, cfg.batch_size // 2, 1)
    batch_action = torch.zeros((cfg.horizon, cfg.batch_size, 2), device=agent.device)
    batch_reward = torch.full_like(batch_action[..., :1], -.5)
    batch_term = torch.zeros_like(batch_reward)
    batch_term[-1, 0] = 1
    captured = CapturedUpdate(agent._update, agent.device)
    for _ in range(4):
        captured(batch_obs, batch_action, batch_reward, batch_term)
    assert captured.graph is not None and not captured.disabled
    q = model._Qs.params["2", "weight"]
    target = model._target_Qs_params["2", "weight"]
    previous_q, previous_target = q.detach().clone(), target.clone()
    policy = next(model._pi.parameters())
    previous_policy = policy.detach().clone()
    losses = captured(batch_obs, batch_action, batch_reward, batch_term)
    assert all(torch.isfinite(value) for value in losses.values())
    assert not torch.equal(previous_q, q) and not torch.equal(previous_policy, policy)
    ema_error = (target - previous_target.lerp(q.detach(), cfg.tau)).abs().max().item()
    assert ema_error < 2e-7
    next_z = model.encode(batch_obs[1:], None)
    td_target = agent._td_target(next_z, batch_reward, batch_term, None)
    torch.testing.assert_close(td_target[-1, 0], batch_reward[-1, 0])
    assert not torch.equal(td_target[-1, 1], batch_reward[-1, 1])
    print(json.dumps(dict(single_and_batched_mppi_agree=True, warm_start_isolated=True, cuda_graph=True,
                          terminated_masks_target=True, time_limit_bootstraps=True,
                          q_ema_max_abs_error=ema_error, consistency_loss=losses["consistency_loss"].item(),
                          reward_loss=losses["reward_loss"].item(), value_loss=losses["value_loss"].item())))


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    cfg = json.loads((here.parent / "migration_fixed/h3-100000-steps/configs/tdmpc2-seed-1.json").read_text())
    data = Path(cfg["drive_validation_dir"])
    examples = json.loads((here / "womd-data.json").read_text())["validation"]["examples"]
    check_traffic(data, examples, here / "legacy-native")
    obs = check_controls(data, examples)
    check_replay()
    check_model(cfg, obs)
