"""Short CPU check of C_v7 first-life labels, not a training run."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch
from tensordict import TensorDict

root = Path(__file__).resolve().parent
sys.path[:0] = [str(root), str(root.parent / "C_v6"), str(root.parent)]
from cv7_replay import Collector, Replay


def episode(n, event=None, start=10_000, reached=True):
    rows = torch.arange(n+1)
    z = torch.zeros(n+1)
    term = z.clone()
    term[0] = float("nan")
    term[-1] = float(reached)
    obs = torch.zeros(n+1,1121)
    obs[:,0] = rows.float()
    ev = z.byte()
    if event:
        ev[event[0]] = event[1]
    goal = z.clone()
    if reached and not event:
        goal[-1] = 1.5
    return TensorDict(dict(obs=obs, action=torch.stack((rows,rows),1).float()/100,
                           reward=goal+0.1, terminated=term, truncated=rows==90, event=ev,
                           task_clock=torch.stack(((90-rows)/90, z+1),1),
                           time_limit=rows==90, condition=torch.ones(n+1,3),
                           collection_world_step=start+16*rows, map_id=rows*0,
                           r_goal=goal, m_i=z+1.5), batch_size=(n+1,))


def test_replay():
    env = SimpleNamespace(size=1, cap=3, max_steps=90, width=1121,
        cfg={"goal_radius": 2.}, conditions=np.ones((1,3,3)), active_mask=np.ones((1,3),bool),
        obs_all=np.zeros((1,3,1121)), init_distances=np.array([[1.,6.,50.]]),
        track_ids=np.arange(3)[None], maps=[0], targets=[0])
    collector = Collector(env)
    assert collector.m_i.tolist() == [[0.,.75,1.5]]
    cfg = SimpleNamespace(horizon=3,seed=1,drive_envs=16,buffer_size=512,
                          steps=512,batch_size=4,multitask=False)
    def new():
        return Replay(cfg,256,90,"D",device="cpu")
    # One real Collector commit on a synthetic frame. The goal is a subterm
    # of total reward, and neither may be replaced during Replay insertion.
    r = new()
    collector.length[0,1] = 1
    collector.tick_tape[0,1,1] = 16
    collector.term[0,1,1] = 1.
    collector.task_clock[0,1,:2] = [[1.,.5],[89/90,.5]]
    collector.r_goal[0,1,1] = .75
    collector.ep_terms[0,1,:3] = [.01, 0., .75]
    collector.rewards[0,1,1] = collector.returns_ddr[0,1] = .76
    assert collector._commit_slot(0,1,r,None,16)
    row = r._buffer._storage.get(1)
    assert row["r_goal"] == row["m_i"] == .75 and row["reward"] == .76
    assert not r.queue and r.counts["warmup"] == 1
    r = new()
    r.add(episode(5, event=(2,1), start=9_984))  # warmup crossover
    r.add(episode(1))
    r.add(episode(2))
    r.add(episode(3, event=(3,2)))
    r.add(episode(90))
    r.add(episode(90, reached=False))
    assert r.num_eps == 6 and len(r.queue) == 5
    restored = new()
    restored.restore(r.save_state())
    window = restored._buffer._storage.get(torch.tensor([[0,2],[1,3],[2,4],[3,5]]))
    obs, actions, reward, packed, task = restored._prepare_batch(window)
    assert task is None and obs.shape == (4,2,1126) and packed.shape == (3,2,9)
    assert packed[:,0,5].tolist() == [1,1,0] and packed[:,0,8].tolist() == [1,0,0]
    assert not packed[:,1,5].any() and packed[1,0,7] == 1
    assert (packed[...,6] == 1.5).all()
    o,a,y,w = restored.pop_outcome(11440, remaining_updates=4)
    assert o[:,0].tolist() == [0.,0.,1.] and y.tolist() == [0,1,0]
    torch.testing.assert_close(a[:,0], (o[:,0]+1)/100)
    assert w.tolist() == [.5,.25,.25]
    assert restored.pop_outcome(11440,3)[2].tolist() == [91]*3
    assert restored.pop_outcome(11440,2)[2].tolist() == list(range(89,-1,-1))
    assert restored.pop_outcome(11440,1)[2].tolist() == [92]*90
    assert restored.pop_outcome(11456,16) is None
    stats = restored.supervision_summary()
    assert stats["supervised_actions"] == 186 and stats["excluded_crossing"] == 1
    assert stats["supervised_vehicles"] == 5 and stats["supervised_update_fraction"] == .8
    return stats


if __name__ == "__main__":
    print(test_replay())
