"""Throughput on temporary, initialized clones only."""
import copy
import gc
from io import StringIO
import json
from time import perf_counter

import numpy as np
import torch
from tensordict import TensorDict

from assets import (OUT, PHYS, SEED, audit_cache, frozen_partner, master_agent, physical_model, read,
                    replay_source, saved_replay, write)
from segmented import Segmented
from replay_history import HistoryCostReplay
from replay4 import history_np
from spowl_agent import StructuredSPOWL, layout_for_loading, configuration
from spowl_planning import SafePlanning
from trainer.pufferdrive import CapturedUpdate
from native_reward_env import DenseBatch
from training import Collector

ARMS = ('A','B','C')
MODES = ('Eager','torch.compile','CapturedUpdate')
FORMAL_OPTIMIZER_STEPS = 0
FORMAL_CHECKPOINT_WRITES = 0


class PhysicalClone(StructuredSPOWL):
    def update_pi(self,zs,task):
        args=self.history_payload
        obj=Segmented(self,self.partner,self.phys)
        path=obj.rollout(*args,self.cfg.horizon,detached=self.arm=='B',record_risk=False)
        # Step 0 deliberately keeps RunningScale untouched for B/C.
        scale=self.scale.value.detach().clone()
        y=obj.objective(path,1,scale)
        params=tuple(self.model._pi.parameters())
        values=torch.autograd.grad(y['total'],params)
        for p,g in zip(params,values,strict=True):
            p.grad=g
        g=torch.nn.utils.clip_grad_norm_(params,self.cfg.grad_clip_norm)
        self.pi_optim.step()
        self.pi_optim.zero_grad(set_to_none=True)
        return dict(pi_loss=y['total'],pi_grad_norm=g,pi_scale=scale,phi_AL=y['AL'])


class Planner(SafePlanning):
    predictions=StructuredSPOWL.predictions
    cost_values=StructuredSPOWL.cost_values

    def __init__(self,agent,n):
        self.cfg=copy.deepcopy(agent.cfg)
        self.cfg.horizon=3
        self.model,self.safe=agent.model,agent.safe
        self.discount,self.cost_discount=agent.discount,agent.cost_discount
        self.device=agent.device
        self.plan_mean=torch.zeros((3,n,2),device=self.device)


def prepare_replay(saved,cfg):
    src=replay_source(saved)
    tmp_cfg=copy.deepcopy(cfg)
    tmp_cfg.buffer_size=4096
    replay=HistoryCostReplay(tmp_cfg)
    e=np.asarray(saved['episode_boundaries'],dtype=np.int64)
    earliest=saved['total_replay_rows']-saved['buffer']['_storage']['_len']
    valid=np.flatnonzero((e[:,0]>=earliest)&(e[:,1]>cfg.horizon))
    gen=np.random.default_rng(SEED+18)
    for i in gen.permutation(valid):
        start,n=e[i]
        ix=(start+np.arange(n))%saved['buffer']['_storage']['_len']
        d={k:src[k][ix].clone() for k in ('obs','action','reward','terminated','truncated','event',
                                          'initial_goal_distance','clean_goal')}
        replay.add_native(TensorDict(d,batch_size=[n]))
        if replay.total_rows>=2048:
            break
    assert replay.total_rows>=2048
    return replay


def start_clone(saved,master,arm):
    cfg,safety=configuration()
    cfg.horizon,cfg.compile=(5,False)
    constructor=StructuredSPOWL if arm=='A' else PhysicalClone
    clone=constructor(cfg,layout_for_loading(saved['native_layout']),safety)
    clone.model.load_state_dict(copy.deepcopy(master.model.state_dict()),strict=True)
    clone.model.eval()
    assert all(torch.equal(v,clone.model.state_dict()[k]) for k,v in master.model.state_dict().items() if torch.is_tensor(v))
    if arm!='A':
        clone.arm=arm
        clone.partner=frozen_partner(clone.device)
        clone.phys=physical_model(clone.device)
    return clone


def update_for(agent,mode):
    def update(payload,actions,rewards,labels,task=None):
        if isinstance(agent,PhysicalClone):
            agent.history_payload=(payload['obs'][0],payload['partner_history'][0],payload['partner_has'][0],
                                   payload['prev_action'][0],payload['has_prev'][0])
        return agent._update(payload['obs'],actions,rewards,labels,task)
    if mode=='CapturedUpdate':
        return CapturedUpdate(update,agent.device)
    if mode=='torch.compile':
        if isinstance(agent,PhysicalClone):
            # The measured complete update contains an eager physical Actor
            # segment. The all-in-one compiled B graph hit a two-hot scatter
            # device assertion; the original loss and decoder stay unchanged.
            agent.update_pi=torch.compiler.disable(agent.update_pi)
        return torch.compile(update,options={'triton.cudagraphs':False},dynamic=False)
    return update


def batch(replay):
    return replay.packed_window(replay.sample_updates(1)[0])


def updates(agent):
    state=agent.pi_optim.state
    return int(next(iter(state.values()))['step'].item()) if len(state) else 0


def measure(saved,master,replay,arm,mode):
    torch.manual_seed(SEED+19)
    clone=start_clone(saved,master,arm)
    original=clone.scale.value.detach().clone()
    run=update_for(clone,mode)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    device_free,total=torch.cuda.mem_get_info()
    init_memory=torch.cuda.memory_allocated()
    reference=batch(replay)
    start=perf_counter()
    for i in range(4):
        y=run(*reference)
        torch.cuda.synchronize()
    setup=perf_counter()-start
    warmups=updates(clone)
    torch.cuda.reset_peak_memory_stats()
    memory_setup=torch.cuda.memory_allocated()
    times=[]
    for i in range(5):
        data=batch(replay)
        torch.cuda.synchronize()
        start=perf_counter()
        y=run(*data)
        torch.cuda.synchronize()
        times.append(1000*(perf_counter()-start))
    finite=all(torch.isfinite(v).all().item() for v in y.values())
    assert updates(clone)>warmups and (arm=='A' or torch.equal(original,clone.scale.value))
    captured=bool(isinstance(run,CapturedUpdate) and run.graph is not None and not run.disabled)
    out=dict(status='PASS' if finite and (mode!='CapturedUpdate' or captured) else 'FAIL',
             finite=finite,compile_scope=('critic compiled; physical actor eager' if mode=='torch.compile' and arm!='A'
                else 'whole update entry' if mode=='torch.compile' else None),captured=captured if mode=='CapturedUpdate' else None,
             median_ms=float(np.median(times)),p95_ms=float(np.quantile(times,.95)),times=times,setup_s=setup,
             peak_allocated_GB=torch.cuda.max_memory_allocated()/1e9,
             peak_reserved_GB=torch.cuda.max_memory_reserved()/1e9,free_GB_at_start=device_free/1e9,
             initial_GB=init_memory/1e9,steady_GB=memory_setup/1e9,temp_clone_updates_executed=updates(clone),
             independent_weight_reset=True)
    del run,clone
    gc.collect()
    torch.cuda.empty_cache()
    return out


def e2e(saved,master,replay,arm,mode):
    torch.manual_seed(SEED+20)
    clone=start_clone(saved,master,arm)
    run=update_for(clone,mode)
    maps=[r['map_id'] for r in read(PHYS/'stage7_critic_calibration/configs/cal_split.json')['cal_train']
          if r['distance']>20][:16]
    env=DenseBatch(clone.cfg.drive_map_dir,len(maps),SEED+20,clone.cfg.drive_workers,map_ids=maps,evaluation=True)
    planner=Planner(clone,len(maps))
    collector=Collector(env)
    episode_log=StringIO()
    initial_episodes=replay.num_eps
    first=np.ones(len(maps),bool)
    enabled=np.ones(len(maps),bool)
    try:
        data=batch(replay)
        for _ in range(4):
            run(*data)
        torch.cuda.synchronize()
        warm=updates(clone)
        n=0
        start=perf_counter()
        for tick in range(16):
            action,warm_mean,_,failed,_=planner.step_actions(env.obs,first,mode='full_spowl',evaluation=False)
            assert not failed.any()
            planner.plan_mean.copy_(warm_mean)
            collector.append(env,action,enabled,replay,episode_log,n)
            first=env.stats['terminal'].astype(bool)|env.stats['truncated'].astype(bool)|env.replaced
            # Bootstrap from captured native episodes. New completed episodes are
            # written to the temporary history Replay by the original collector.
            for _ in maps:
                run(*batch(replay))
                n+=1
            if (tick+1)%4==0:
                print(arm,'collector steps',n,'/256',flush=True)
        torch.cuda.synchronize()
        duration=perf_counter()-start
        optimizer_updates=updates(clone)
        assert optimizer_updates-warm==n,(optimizer_updates,warm,n)
    finally:
        env.close()
    sps=n/duration
    return dict(n_steps=n,planner='full_spowl H3, implicit',seconds=duration,SPS=sps,
                time_hours={k:steps/sps/3600 for k,steps in [('200K_1seed',200_000),
                    ('1M_3seeds',3_000_000),('2M_3seeds',6_000_000)]},
                temp_clone_updates_executed=optimizer_updates,mode=mode,new_episodes=replay.num_eps-initial_episodes)


def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('task',choices=('update','e2e','finish'))
    parser.add_argument('--arm',choices=ARMS)
    parser.add_argument('--mode',choices=MODES)
    args=parser.parse_args()
    update_path=OUT/'check03_updates.json'
    end_path=OUT/'check03_e2e_progress.json'
    results=read(update_path) if update_path.is_file() else {}
    end=read(end_path) if end_path.is_file() else {}
    if args.task=='finish':
        assert len(results)==9 and len(end)==3
        failed_collector_warmups = 4*len(list(OUT.glob('collector_initial_*.log')))
        write('check03.json',dict(updates=results,end_to_end=end,formal_optimizer_steps=0,
               formal_checkpoint_writes=0,any_writeback_to_formal_assets=False,
               formal_master_parameter_versions_unchanged=all(x.get('master_versions_unchanged',True)
                    for x in (*results.values(),*end.values())),
               discarded_collector_warmup_updates=failed_collector_warmups,
               temp_clone_updates_executed=failed_collector_warmups+sum(x.get('temp_clone_updates_executed') or 0
                    for x in (*results.values(),*end.values())),
               discarded_full_compile_B_attempt_updates='0–3, device assert prevented reading optimizer counters'))
        return

    audit_cache()
    assert (OUT/'check02_native.json').exists() and (OUT/'check02_ood.json').exists()
    torch.set_num_threads(3)
    saved=saved_replay()
    master=master_agent(saved,5)
    before={k:v._version for k,v in master.model.state_dict(keep_vars=True).items() if torch.is_tensor(v)}
    replay=prepare_replay(saved,master.cfg)
    arm,mode=args.arm,args.mode
    if args.task=='update':
        key=f'{arm}/{mode}'
        assert key not in results
        r=measure(saved,master,replay,arm,mode)
        target,fn=results,'check03_updates.json'
    else:
        valid=[(v['median_ms'],m) for m in MODES if (v:=results.get(f'{arm}/{m}',{})).get('status')=='PASS']
        assert valid,(arm,'no successful execution mode')
        mode=min(valid)[1]
        key=arm
        r=e2e(saved,master,replay,arm,mode)
        target,fn=end,'check03_e2e_progress.json'
    after={k:v._version for k,v in master.model.state_dict(keep_vars=True).items() if torch.is_tensor(v)}
    assert before==after
    r['master_versions_unchanged']=True
    target[key]=r
    write(fn,target)
    print(key,r,flush=True)


if __name__=='__main__':
    main()
