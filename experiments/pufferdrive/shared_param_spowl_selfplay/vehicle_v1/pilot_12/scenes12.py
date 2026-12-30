"""Read-only telemetry from the actual dev evaluator."""
import os
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
import torch
from eval11 import scenarios, rollout
from results12 import load, identity, write

os.environ['P11_WOMD'] = '1'
from model11 import VehicleEnv, load_model
from common_sp import EVAL_SEED

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'runs/scene_study'
FIELDS = ('accel','steer','speed_mps','reference_speed_mps','ttc_capped_s','nearest_lead_gap',
          'flow_alignment','lane_found','threat','post_x','post_y','post_heading','road','distance','goal_angle')


@torch.inference_mode()
def trace(group, step):
    k,y,rows = load(group,'dev',step)
    who = {name:(r,o) for name,r,o in zip(k,rows,y)}
    ag, _ = load_model(ROOT/f'runs/s1/{group}/checkpoints/step-{step:08d}.pt')
    directory, cases = scenarios('dev')
    panel = np.zeros((len(cases),90,len(FIELDS)),np.float32)
    summary = []
    for start in range(0,len(cases),48):
        batch = cases[start:start+48]
        n = len(batch)
        tape = panel[start:start+n]
        initial = {}

        class Record(VehicleEnv):
            t = 0
            def step_all_agents(self, a, live):
                if self.t==0:
                    initial.update(pos=self.motion(), goal=np.array([self.dump(i)[0,18:20] for i in range(n)]),
                                   events=self.reset_events[:,0].copy())
                out = super().step_all_agents(a,live)
                t = self.t
                tape[live,t,:2] = a[live,0]
                tape[live,t,2:-2] = self.components[live,0][:,[self.ix[f] for f in FIELDS[2:-2]]]
                motion = out['motion'][live]
                delta = initial['goal'][live] - motion[:,:2]
                tape[live,t,-2] = np.linalg.norm(delta,axis=1)
                da = np.arctan2(delta[:,1],delta[:,0])-motion[:,4]
                tape[live,t,-1] = np.degrees(np.arctan2(np.sin(da),np.cos(da)))
                self.t += 1
                return out

        with patch('model11.VehicleEnv',Record):
            replayed = rollout(ag,False,directory,batch,False)
        pos, goal = initial['pos'],initial['goal']
        speed = np.linalg.norm(pos[:,2:4],axis=1)
        ticks = np.array([r['steps'] for r in replayed])
        for i,case in enumerate(replayed):
            row,old = who[identity(case)]
            assert (old,int(row['steps']))==(case['outcome'],ticks[i]), (case['map_id'],old,case['outcome'],ticks[i])
            v = tape[i,:ticks[i]]
            assert np.isfinite(v).all()
            d = v[:,-2]
            j = int(np.argmin(d))
            prior = v[-11:-1]
            threatened = np.flatnonzero(v[:-1,8]>0)
            summary.append(dict(**row, start_speed=speed[i], reset_event=initial["events"][i],
                start_x=pos[i,0],start_y=pos[i,1],start_yaw=pos[i,4],goal_x=goal[i,0],goal_y=goal[i,1],
                min_m=d[j],min_tick=j+1,end_m=d[-1],min_speed=v[j,2],end_speed=v[-1,2],
                max_speed=v[:,2].max(),turn_deg=np.degrees(np.abs(np.diff(np.unwrap(np.r_[pos[i,4],v[:,11]]))).sum()),
                warning_ticks=len(v)-1-int(threatened[0]) if len(threatened) else 0,
                accel_pre=prior[:,0].mean() if len(prior) else '', steer_pre=np.abs(prior[:,1]).mean() if len(prior) else '',
                braking_pre=np.mean(prior[:,0]<-.95) if len(prior) else '',
                road_pre=prior[:,12].mean() if len(prior) else ''))
    path=OUT/f'{group}{step//1000}'
    path.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path/'trace.npz',tape=panel,fields=FIELDS)
    write(path/'cases.csv',summary)
    print(path,'all 768 identities, first outcomes and event ticks match')


if __name__ == '__main__':
    for name in sys.argv[1:]:
        trace(name[0], int(name[1:])*1000)
