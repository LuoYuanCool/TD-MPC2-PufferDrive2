"""Matched self-play returns on the fixed training-pool dev maps."""
import argparse
from pathlib import Path

import numpy as np
import torch

from eval11 import save, scenarios


@torch.inference_mode()
def rollout(agent, map_dir, rows):
    from common_sp import EVAL_SEED
    from model11 import VehicleEnv

    ids = [int(r['map_id']) for r in rows]
    env = VehicleEnv(map_dir, len(ids), EVAL_SEED, 1, map_ids=ids,
                     evaluation=True, condition_mode='default', route='Global')
    try:
        for i, row in enumerate(rows):
            assert env.identity(i)['scenario_id'] == row['scenario_id']
        active = env.active_mask.astype(bool)
        live = active.copy()
        tracks = env.track_ids.copy()
        distances = env.init_distances.copy()
        actions = np.zeros((*active.shape, 2), np.float32)
        steps = np.zeros(active.shape, np.int32)
        outcome = np.full(active.shape, -1, np.int8)
        sums = np.zeros((*active.shape, 5), np.float64)
        for t in range(env.max_steps):
            lanes = live.any(axis=1)
            if not lanes.any():
                break
            # Finished peers still react while any first life on their map remains.
            acted = active & lanes[:, None]
            x = torch.as_tensor(env.actor_observations()[acted], device=agent.device)
            z = agent.model.encode(x, None)
            actions[acted] = agent.model._pi(z).chunk(2, -1)[0].tanh().cpu().numpy()
            if not np.isfinite(actions).all():
                raise FloatingPointError('Non-finite Actor output')
            step = env.step_all_agents(actions, lanes)
            assert step['step_mask'][live].all()
            r = step['rewards_ddr']
            goal = step['reward_terms']['goal']
            sums[live] += np.stack((r, step['reward_terms']['drive'], goal,
                                    (r-goal)*.95**t, goal*.99**t), -1)[live]
            steps[live] += 1
            # First incident fixes the outcome but does not end DDR accumulation.
            event = step['events']
            first = live & (outcome == -1) & (event > 0)
            outcome[first] = event[first]
            end = live & (step['terminated'] | step['truncated'])
            clean = end & (outcome == -1)
            outcome[clean] = np.where(step['reached'][clean], 0, 3)
            live &= ~end
        assert not live.any() and np.isfinite(sums[active]).all()
        return [dict(map_id=ids[i], scenario_id=rows[i]['scenario_id'], track_id=int(tracks[i, s]),
                     steps=int(steps[i, s]), outcome=int(outcome[i, s]),
                     initial_distance=float(distances[i, s]), raw=sums[i, s, 0],
                     drive=sums[i, s, 1], goal=sums[i, s, 2],
                     discounted_process=sums[i, s, 3], discounted_goal=sums[i, s, 4])
                for i, s in zip(*np.nonzero(active))]
    finally:
        env.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    # Preserve the local arm path across the model import and checkpoint symlink.
    checkpoint = parser.parse_args().checkpoint.absolute()
    from model11 import load_model
    agent, saved = load_model(checkpoint)
    map_dir, cases = scenarios('dev')
    results = []
    for i in range(0, len(cases), 32):
        results.extend(rollout(agent, map_dir, cases[i:i+32]))
    assert len(results) == 4861
    out = checkpoint.parents[1] / 'eval' / str(saved['gradient_updates'])
    out.mkdir(parents=True, exist_ok=True)
    save(out/'reward.csv', results)
