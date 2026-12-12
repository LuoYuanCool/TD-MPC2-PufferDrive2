"""Short native checks of the actual C_v6 Classic motion, DDR hook and time boundary."""
import csv
import ctypes as ct
import numpy as np
from cv6_env import ROOT, ROUTES, cv6_bridge, common_sp

CASES = {
    "long_cruise": (0,121,20,0),
    "long_brake_to_10": (0,121,20,-4),
    "short_cruise": (0,40,10,0),
    "short_accel": (0,40,10,4),
    "lead": (1,121,15,0),
    "curve": (2,121,15,0),
    "arrival_follower_first": (3,121,15,0),
    "arrival_leader_first": (4,121,15,0),
    "last_tick_arrival": (0,91,10,0),
    "timeout": (0,200,10,0),
    "fast_start": (5,40,25,0),
}


def check():
    lib, params, columns = cv6_bridge()
    probe=lib.cv6_probe
    probe.argtypes=[ct.c_void_p,ct.c_int,ct.c_int,ct.c_float,ct.c_float,ct.c_float,ct.c_void_p,ct.c_void_p]
    probe.restype=ct.c_int
    data=[]
    by_route={}
    for route_id,route in enumerate(ROUTES):
        cases={}
        by_route[route]=cases
        for name,(scenario,d0,v0,accel) in CASES.items():
            rows=np.zeros((90,len(columns)),np.float32)
            goal=np.zeros(90,np.float32)
            steps=probe(ct.byref(params),route_id,scenario,d0,v0,accel,rows.ctypes.data,goal.ctypes.data)
            assert 0 < steps <= 90 and np.isfinite(rows[:steps]).all()
            get=lambda name:rows[:steps,columns.index(name)]
            # No incident in these hand-constructed straight and bend frames.
            # Use the same C_v4 event term, flow mask and unit preference weights.
            flow=.003*np.clip(get("flow_alignment"),0,1)*((get("lane_found")>0)&(get("forward_projection")>2.5)&(get("progress")>0))
            total=get("training_reward")+flow
            discounted=total.astype(float)*np.power(.95,np.arange(steps))
            base=np.clip(max(1.4*max(d0-2,0)/9,v0),10,30)
            assert np.allclose(get("v_base"),base,atol=1e-5,rtol=0)
            assert np.allclose(get("reference_speed_mps"),np.minimum.reduce([get("v_free"),get("curve_speed_mps"),get("lead_speed_limit_mps")]))
            if route!="DDR-v3":
                assert np.allclose(get("p_max"),np.clip(.1*get("reference_speed_mps")/.8,0,3.75))
            assert np.allclose(get("progress"),np.clip(get("raw_progress"),-1 if route=="DDR-v3" else -3.75,get("p_max")))
            for t in range(steps):
                data.append(dict(route=route,case=name,step=t+1,d0=d0,v0=v0,
                    tau_before=(90-t)/90,tau_after=(89-t)/90,reached=bool(goal[t]),time_limit=bool(t==89),
                    v_base=get("v_base")[t],v_free=get("v_free")[t],v_curve=get("curve_speed_mps")[t],
                    v_lead=get("lead_speed_limit_mps")[t],v_ref=get("reference_speed_mps")[t],
                    speed_mps=get("speed_mps")[t],raw_progress=get("raw_progress")[t],p_max=get("p_max")[t],
                    progress=get("progress")[t],drive=get("drive_reward")[t],flow=flow[t],risk=get("risk_reward")[t],
                    speed=get("speed_reward")[t],comfort=get("comfort_reward")[t],goal=get("goal_reward")[t],
                    reward=total[t],discounted=discounted[t],cumulative=total[:t+1].sum(dtype=float),
                    cumulative_discounted=discounted[:t+1].sum()))
            cases[name]=dict(steps=steps,reached=bool(goal[steps-1]),total=float(total.sum(dtype=float)),
                discounted=float(discounted.sum()),v_ref=float(get("reference_speed_mps")[0]),
                v_free=float(get("v_free")[0]),ttc_s=float(get("ttc_capped_s")[0]),
                risk=float(get("risk_reward").sum(dtype=float)),drive=float(get("drive_reward").sum(dtype=float)),
                speed=float(get("speed_reward").sum(dtype=float)),goal=float(get("goal_reward").sum(dtype=float)),
                final_speed=float(get("speed_mps")[-1]))
        assert cases["lead"]["v_ref"]<cases["lead"]["v_free"]
        assert cases["curve"]["v_ref"]<cases["curve"]["v_free"]
        assert cases["arrival_follower_first"]==cases["arrival_leader_first"]
        assert 0 < cases["arrival_leader_first"]["ttc_s"] < 3 and cases["arrival_leader_first"]["risk"] < 0
        assert cases["last_tick_arrival"]["steps"]==90 and cases["last_tick_arrival"]["goal"]==1.5
        assert cases["timeout"]["steps"]==90 and not cases["timeout"]["reached"]
    assert by_route["Deadline"]["fast_start"]["v_free"]==25.
    assert by_route["Global"]["fast_start"]["v_free"]==30.
    delta={}
    for route,m in by_route.items():
        delta[route]=dict(long_cruise_minus_brake_discounted=m["long_cruise"]["discounted"]-m["long_brake_to_10"]["discounted"],
                          short_accel_minus_cruise_discounted=m["short_accel"]["discounted"]-m["short_cruise"]["discounted"])
    path=ROOT/"analysis/reward_validation_steps.csv"
    path.parent.mkdir(exist_ok=True)
    with path.open("w",newline="") as out:
        writer=csv.DictWriter(out,list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    results=dict(method="Native move_dynamics + motion snapshot + measure_ddr_all / ddr_compute; unit preferences and C_v4 flow. No collision/off-road. DDR-v3 uses legacy speed/progress on the same snapshot.",
                 dt=.1,gamma=.95,goal_radius=2.,steps_csv="analysis/"+path.name,
                 scenarios=by_route,contrasts=delta,arrival_order_exact=True,
                 timeout_and_final_reward=True,v0_magnitude_floor=True,
                 cases=dict(long_cruise="d0 121m, v0 20m/s",long_brake_to_10="same, -4m/s² until v=10m/s",
                            short_cruise="d0 40m, v0 10m/s",short_accel="same, +4m/s²",
                            lead="initial 12m centre gap, ego 15m/s, lead 8m/s",curve="two 5m segments turning by atan(4/3)",
                            arrival_order="Swap leader and follower reward calls. Lead arrives and clears velocity between calls.",
                            last_tick_arrival="d0 91m, v0 10m/s, enter <2m on tick 90",timeout="d0 200m at 10m/s",
                            fast_start="d0 40m, v0 25m/s"))
    common_sp.atomic_write_json(ROOT/"reports/reward_validation.json",results)
    print(delta,flush=True)


if __name__=="__main__":
    check()
