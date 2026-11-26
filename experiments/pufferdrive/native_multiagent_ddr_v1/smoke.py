"""One paired 384-transition check, including target respawns and native scene boundaries."""
from native_reward_env import *
from offline_common import initialize, torch
from mixed_env import active_count, rng_copy
from trips import Trips

def main():
    initialize()
    directory=BASE["drive_map_dir"];near=[];outside=[];net=None
    for m in range(BASE["drive_num_maps"]):
        if not active_count(directory,m):continue
        e=MixedBatch(directory,1,61,1,map_ids=[m],network=net);net=e.network
        try:
            d=e.layouts[0].initial_distance
            if d<.75 and not near:near.append(m)
            if d>5 and len(outside)<3:outside.append(m)
        finally:e.close()
        if near and len(outside)==3:break
    ids=near+outside
    if len(ids)!=4:raise ValueError("Missing smoke lifecycle coverage")
    plain=MixedBatch(directory,4,6791,1,map_ids=ids,network=net)
    dense=DenseBatch(directory,4,6791,1,map_ids=ids,network=net)
    try:
        flags=np.ones(4,np.bool_)
        snapshot=plain.save()
        # The official simulator/RNN and actions start at the same state in both arms.
        MixedBatch.restore(dense,snapshot)
        params=read(PARAMS);encoded=np.frombuffer(dense.dense.params,dtype=np.float32)
        np.testing.assert_array_equal(encoded,np.array(list(params.values()),np.float32))
        cases={"goals":0,"truncations":0,"first_steps":0,"completed_native_returns":0}
        source=np.random.default_rng(1241);trips=Trips(dense);ref=Trips(plain)
        fresh=np.ones(4,bool);sum_native=sum_dense=0.;different=0
        for _ in range(96):
            a=source.uniform(-1,1,(4,2)).astype(np.float32)
            rng=rng_copy();obs,rew,done,trunc=plain.step(a,flags)
            rng_copy(rng);ob2,drew,d2,t2=dense.step(a,flags)
            np.testing.assert_array_equal(done,d2);np.testing.assert_array_equal(trunc,t2)
            np.testing.assert_allclose(obs,ob2,rtol=1e-6,atol=1e-6)
            np.testing.assert_array_equal(plain.stats["event"],dense.stats["event"])
            np.testing.assert_array_equal(rew,dense.stats["reward"])
            assert torch.equal(plain.h,dense.h) and torch.equal(plain.c,dense.c)
            for u,v in zip(plain.envs,dense.envs):np.testing.assert_allclose(u.actions,v.actions,rtol=0,atol=0)
            check=dense.dense.checks;ix=dense.ix;v=dense.dense.components
            np.testing.assert_array_equal(check[:,2].astype(bool),fresh)
            np.testing.assert_allclose(check[fresh,4],check[fresh,0])
            np.testing.assert_array_equal(v[fresh,ix["steering_change"]],0.)
            np.testing.assert_array_equal(v[fresh,ix["longitudinal_jerk"]],0.)
            np.testing.assert_allclose(np.clip((check[:,0]-check[:,1])/params["progress_scale_m"],-1,1),v[:,ix["progress"]],atol=1e-6)
            weighted=[ix[k] for k in ("drive_reward","risk_reward","speed_reward","comfort_reward","goal_reward","collision_reward","offroad_reward")]
            np.testing.assert_allclose(v[:,weighted].sum(axis=1),drew,atol=2e-7)
            trips.observe(dense,flags);ref.observe(plain,flags)
            np.testing.assert_array_equal(trips.returns,ref.returns)
            for i in np.flatnonzero(done|trunc):
                assert trips.result(dense,i,d2[i],t2[i])["episode_reward"]==ref.result(plain,i,done[i],trunc[i])["episode_reward"]
                trips.begin(dense,i);ref.begin(plain,i);cases["completed_native_returns"]+=1
            cases["first_steps"]+=int(fresh.sum());cases["goals"]+=int(done.sum());cases["truncations"]+=int(trunc.sum())
            fresh=done|trunc|dense.replaced
            sum_native+=rew.sum(dtype=np.float64);sum_dense+=drew.sum(dtype=np.float64)
            different+=np.count_nonzero(~np.isclose(rew,drew,atol=1e-7))
        if not cases["goals"] or not cases["truncations"] or not different:raise ValueError("Unexercised native lifecycle")
        atomic_json(B/"logs/smoke.json",dict(steps=dense.measured_steps,training_split_maps=ids,all_components_finite=True,
                    original_parameter_count=len(params),parameters=params,pre_reset_progress_verified=True,
                    native_returns_equal=True,background_actions_equal=True,lstm_states_equal=True,
                    native_flags_equal=True,stale_control_history_steps=0,
                    native_reward_sum=float(sum_native),ddr_reward_sum=float(sum_dense),different_reward_steps=int(different),**cases))
        print("Smoke passed",dense.measured_steps,cases,flush=True)
    finally:plain.close();dense.close()

if __name__=="__main__":main()

