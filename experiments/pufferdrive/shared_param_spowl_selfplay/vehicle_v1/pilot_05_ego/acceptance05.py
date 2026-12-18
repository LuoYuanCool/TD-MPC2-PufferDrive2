"""Small native checks, using frozen WOMD validation records plus contact fixtures."""
import json
from pathlib import Path
import struct
from unittest.mock import patch

import numpy as np
from env05 import VehicleEnv, ROOT, BUILD, paths, native, common
from vehicle_v1.tests.scenes import generate


def original(folder, mid):
    with (Path(folder)/f'map_{mid:03d}.bin').open('rb') as f:
        name,sdc,n=struct.unpack('<16sii', f.read(24))
        f.read(4*n)
        count,_=struct.unpack('<ii',f.read(8))
        rows = []
        for _ in range(count):
            _,typ,track,n=struct.unpack('<4i',f.read(16))
            xyz=np.fromfile(f,dtype='<f4',count=7*n).reshape(7,n)
            valid=np.fromfile(f,dtype='<i4',count=n)
            fields=struct.unpack('<6fi',f.read(28))
            rows.append((typ,track,xyz,valid,np.array(fields[3:5],np.float32)))
        return name.decode(), sdc, rows


def run():
    manifest=json.loads((ROOT.parent/'manifests/fixed.json').read_text())
    folder=manifest['map_dir']
    ids=[7199,2538,4394,6075]
    assert all(mid in manifest['map_ids'] for mid in ids)
    records=[original(folder,mid) for mid in ids]
    env=VehicleEnv(folder,len(ids),common.EVAL_SEED,1,map_ids=ids,evaluation=True,route='Global')
    assert env.max_steps==90 and env.cfg['dt']==.1 and env.cfg['goal_radius']==2.
    visible=[0]*3
    validated=[0]*3
    gaps=returns=0
    max_err=0.
    identities=[]
    for i,(name,slot,rows) in enumerate(records):
        x=env.identity(i)
        assert x['scenario_id']==name and x['target_is_sdc'] and x['target_track_id']==rows[slot][1]
        assert x['sdc_index']==slot and x['controlled_agents']==1 and x['ppo_agents']==0
        assert x['native_replay_agents']==x['noncontrolled_agents']
        expected=[i for i,r in enumerate(rows) if i!=slot and r[3][0]][:31]
        assert env.dump(i)[1:,0].tolist()==expected
        np.testing.assert_array_equal(env.dump(i)[0,18:20],rows[slot][4]-env.origin[i])
        identities.append(x)
    active=np.ones(len(ids),bool)
    acted=np.zeros((len(ids),env.cap,2),np.float32)
    acted[:,0]=[.8,.16]
    assert np.all(np.abs(acted)<=1)
    for t in range(22):
        obs=env.actor_observations()[:,0]
        assert obs.shape==(len(ids),1126) and np.isfinite(obs).all()
        assert np.all(obs[active,-5:-2]==1)
        for i in np.flatnonzero(active):
            state=env.dump(i)
            partners=obs[i,8:225].reshape(31,7)
            k=0
            for x in state[1:]:
                typ,tid,xyz,valid,_=records[i][2][int(x[0])]
                assert x[1]==tid and x[2]==typ and x[3]==0 and x[4]==1 and x[5]==valid[t]
                if not valid[t]:
                    gaps+=1
                    assert x[6]==-10000. and np.all(x[9:12]==0)
                    continue
                np.testing.assert_array_equal(x[6:8],xyz[:2,t]-env.origin[i])
                assert x[8]==xyz[2,t] and x[12]==xyz[6,t]
                validated[typ-1]+=1
                if t==0 or not valid[t-1]:
                    returns+=int(t>0)
                    assert np.all(x[9:12]==0)
                else:
                    err=np.max(np.abs(x[9:12]-(xyz[:3,t]-xyz[:3,t-1])/.1))
                    max_err=max(max_err,float(err))
                    assert err<.002
                dx,dy=x[6:8]-state[0,6:8]
                if dx*dx+dy*dy>2500:continue
                theta=state[0,12]
                c,s=np.cos(theta),np.sin(theta)
                np.testing.assert_allclose(partners[k,:2]*50,[dx*c+dy*s,dy*c-dx*s],atol=1.e-5)
                visible[typ-1]+=1
                k+=1
            assert not np.any(partners[k:])
        if t==21:break
        begin=env.motion()
        o=env.step_all_agents(acted,active)
        assert (o['steer_rad'][active]==acted[active,0,1]).all()
        assert np.allclose(o['motion'][active,:2], begin[active,:2]+.1*o['motion'][active,2:4],atol=1.e-5)
        active &= ~o['reached'][:,0]
    assert min(visible)>0 and gaps and returns and active[1] and env.bg_actions==0
    record=records[1]
    delta=float(np.linalg.norm(env.motion()[1,:2]-(record[2][record[1]][2][:2,t]-env.origin[1])))
    assert delta>1
    env.close()

    # Synthetic checks use the same production allocator and Classic step.
    folder=generate(BUILD.parent/'fixtures')
    with patch.dict(native.NATIVE_CONFIG['env'],num_maps=6):
        e=VehicleEnv(folder,3,common.EVAL_SEED,1,map_ids=[3,4,5],evaluation=True,route='Global')
    assert (e.active_counts==1).all()
    assert (np.linalg.norm(e.obs_all[:,0,8:10],axis=1)>0).all()
    def tick():return e.step_all_agents(np.zeros((3,32,2),'f'),np.ones(3,bool))
    o=tick()
    assert o['events'][:,0].tolist()==[1,0,1]
    assert o['reached'][0,0] and o['motion'][0,2]==10. and o['reward_terms']['goal'][0,0]==0.
    for _ in range(3):
        assert tick()['events'][1,0]==0 and not np.any(e.obs_all[1,0,8:225])
    assert tick()['events'][1,0]==1
    e.close()
    source=paths()
    assert all(Path(source[k]).parent==BUILD for k in ('bridge','allocator','snapshot','drive','binding'))
    return dict(passed=True,source=source,identities=identities,control_mode='control_sdc_only',
                actor_input=1126,dt=.1,max_steps=90,goal_radius=2.,background_actions=0,
                count_order=['vehicle','pedestrian','cyclist'],real_background_valid_frames=validated,
                real_visible_rows=visible,real_invalid_frames=gaps,real_reentries=returns,
                max_position_error_m=0,max_velocity_error_mps=max_err,goal_positions_exact=True,
                map_2538_ego_displacement_from_log_at_t21_m=delta,
                synthetic_contacts={'vehicle':True,'pedestrian':True,'cyclist':True},
                preclear_terminal_motion=True,same_frame_incident_before_goal=True)


if __name__=='__main__':
    record=run()
    common.atomic_write_json(ROOT/'reports/acceptance05.json',record)
    print('PASS',record)
