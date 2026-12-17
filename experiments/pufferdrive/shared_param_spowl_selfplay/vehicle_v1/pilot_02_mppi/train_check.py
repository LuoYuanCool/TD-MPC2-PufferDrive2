"""Disposable CPU integration check on copies of the actual D scene and FIFO state."""
from pathlib import Path
import numpy as np
import torch
from pilot_model import ROOT as OLD, VehicleEnv, cv4, Replay
import train_marks as tm
from train_marks import StampRing, MarkedCollector

def check():
    ring = StampRing(7, 6)
    ring.write(6, np.array([0,1,3,7],np.uint8))
    assert ring.lookup(np.array([[6]])).ravel().tolist() == [1,3,7]
    try:
        ring.lookup(np.array([[1]]))
    except RuntimeError:
        pass
    else:
        raise AssertionError('wrap guard missing')
    from types import SimpleNamespace
    source=OLD/'D/checkpoints/resume-00300000.pt'
    s=torch.load(source,weights_only=False,mmap=True,map_location='cpu')
    c=SimpleNamespace(**s['runtime']['algorithm'])
    from train02 import frozen_training_pool
    from vehicle_v1.env import cv6_env
    from unittest.mock import patch
    with patch.object(cv6_env.cv4,'training_pool',frozen_training_pool):
        env=VehicleEnv(c.drive_map_dir,c.drive_envs,1,2,evaluation=False,route='Global')
    try:
        rep=Replay(c,200000,90,'fixed_length',device='cpu')
        rep.restore(s['replay'])
        col=MarkedCollector(env,rep.capacity,rep.total_rows)
        col.restore(s['collector'])
        env.restore(s['simulator'])
        print('Restored',env.ticks, rep.total_rows, rep._storage_device,flush=True)
        agent=SimpleNamespace(model=SimpleNamespace(training=False))
        rnd=np.random.default_rng(1)
        tm.policy_actions=lambda ag,obs,deterministic:rnd.uniform(-.05,.05,(len(obs),2)).astype(np.float32)
        class Overlay:
            def plan(self,obs,actor,amp,keys,mode):
                return actor+.1, dict(accept=np.ones(len(obs)),valid=np.ones(len(obs)))
        fresh=called=replaced=draws=0
        for step in range(1,108):
            world=310000+16*step
            _,out=col.step(env,agent,Overlay(),rep,None,world)
            replaced+=out['primary']['changed']
            draws+=len(out['resets'])
            called+=out['primary']['called']
            fresh+=len(col.committed)
            rep.pending.clear()
            for j in range(16):
                rep.pop_outcome(world,16-j)
            data,starts,details=col.sample(rep,16,world)
            if step<8:
                print(step, int(out['eligible']), len(col.committed), out['resets'])
            if step==12:
                saved=col.assignment_state()
                col.restore_assignment(saved)
        print('CPU passed', fresh, called, replaced, draws)
        assert fresh and called==replaced>0 and draws>=16
    finally:
        env.close()

if __name__=='__main__':
    check()
