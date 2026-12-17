from vehicle_v1.env import *
from vehicle_v1.tests.scenes import generate
from unittest.mock import patch

def test():
    p=generate(BUILD.parent/'fixtures')
    with patch.dict(native.NATIVE_CONFIG['env'],num_maps=6):
        e=VehicleEnv(p,6,1,1,map_ids=list(range(6)),evaluation=True,route="Global")
    a=np.zeros((6,32,2),'f')
    def step():return e.step_all_agents(a,np.ones(6,bool))
    initial=e.dump().copy()
    assert e.active_counts.tolist()==[2,2,1,1,1,1]
    assert (e.track_ids[:2,:2]==[101,102]).all()
    assert e.reset_events[:,0].tolist()==[0,0,1,0,0,0]
    assert e.obs_all[:,0,5].tolist()==[0,0,1,0,0,0]
    o=step()
    order=[]
    for i in range(2):
        vals=e.dump(i)
        _,_,bg,ped,bike,park,slow,reverse,fallback=vals
        assert np.allclose(vals[2:,9],[5.,1.,-2.,0.,.2,-4.,3.],atol=1.e-4)
        assert np.isclose(bg[6]-vals[0,6],8.5)
        np.testing.assert_allclose(e.obs_all[i,0,8:8+31*7].reshape(-1,7)[1:8,6]*100,vals[2:,9],atol=1e-6)
        lead=o['kinematics']['v_lead'][i,0]
        assert np.isclose(lead,5+(8.5-4-2)/1.5)
        order.append(dict(x=float(bg[6]-vals[0,6]),speed=float(bg[9]),lead=float(lead)))
    assert o['events'][:,0].tolist()==[0,0,0,1,0,1]
    assert o['terminated'][2:4,0].all()
    assert o['reward_terms']['goal'][2:4,0].tolist()==[.09375,0.]
    e.lib.vehicle_pause(e.ptrs[1],104,0)
    e.lib.vehicle_pause(e.ptrs[1],105,1)
    for t in range(2,91):
        o=step()
        x=e.dump(4)[1]
        if t in (2,3,4):
            assert not x[5] and (x[9:12]==0).all() and (e.obs_all[4,0,8:225]==0).all()
            assert o['events'][4,0]==0 and o['kinematics']['v_lead'][4,0]==30
        if t==5:
            assert x[5] and x[9]==0 and o['events'][4,0]==1 and o['return_collision'][4,0]==1
        if t==6:
            assert np.isclose(x[9],-4.) and np.isclose(e.obs_all[4,0,14],-.04)
            assert np.allclose(e.dump(1)[3:5,6],vals[3:5,6])
    assert o['scene_reset'].all()
    assert np.array_equal(initial,e.dump()),(initial,e.dump())
    e.close()
    return dict(order=order,pedestrian_first_event=1,cyclist_first_event=1,reset_only_goal=.09375,incident_goal=0,
                gap=[2,3,4],recovery=[5,0.],return_collision=1,stopped_and_removed=True,auto_reset=90)
if __name__=='__main__':print(test())
