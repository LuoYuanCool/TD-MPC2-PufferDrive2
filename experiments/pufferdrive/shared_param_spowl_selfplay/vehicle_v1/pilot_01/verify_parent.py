"""Disposable one-update continuation test; never appends transitions to a formal run."""
from pathlib import Path
import gc
import io
import json
import numpy as np
import torch

from pilot_model import ROOT, B_P, cv4, create_agent, Collector, Replay, VehicleEnv, policy_actions
from train import PARENT, PARENT_CHECK, EXPERIMENT, route_spec, restore_agent
from pilot_test import paired

base = cv4.base
PROBE = ROOT/'build/parent_probe.pt'


def parent_stat():
    return [PARENT.stat().st_size, PARENT.stat().st_mtime_ns]


def flatten_state(obj):
    """Model, target networks, running scale and optimizer tensors in stable order."""
    def visit(x):
        if torch.is_tensor(x):
            if not x.is_meta:
                yield x.detach().float().reshape(-1).cpu()
        elif isinstance(x,dict):
            for key in sorted(x, key=str):
                yield from visit(x[key])
        elif isinstance(x,(list,tuple)):
            for value in x:
                yield from visit(value)
    return torch.cat(list(visit(obj)))


def next_step(ag,learner,replay,env,col,*,source):
    # Only called on a disposable clone or on the retired in-memory common
    # objects *after* the formal checkpoint and completion record are closed.
    assert int(ag.model.actor_update_count)==learner.online.updates==learner.pid.total['n']==100000
    assert learner.pid.calibration['step']==100000 and learner.which==(True,False)
    assert not learner.pid.total['active'] and not (replay.pending or replay.queue or replay.full)
    assert replay.capacity==1_000_000 and env.size==16
    active=env.active_mask.astype(bool)
    actions=np.zeros((env.size,env.cap,2),dtype=np.float32)
    before=env.actor_observations()[active].copy()
    actions[active]=policy_actions(ag,before,deterministic=False)
    step=env.step_all_agents(actions,np.ones(16,dtype=bool))
    world=110016
    col.observe_and_commit(env,actions,step,replay,None,world)
    if replay.pending:
        learner.pid.refresh(replay.pending,100001)
    sample=replay.sample_updates(env.size,world_step=world)
    batch=base.UpdateBatches(sample,replay).sample()
    long=(sample['initial_goal_distance'][0,:1,:,None]>=100).to(ag.device)
    outcome=replay.pop_outcome(world,16)
    learner.logs=dict(m1=io.StringIO())
    # Both disposable runs take the same eager diagnostic path. A live CUDA graph
    # and a freshly reconstructed graph can have different capture warmup phases.
    stats,_=learner.update((*batch,long),100000,outcome=outcome,compute_grad_diag=True)
    assert learner.online.updates==int(ag.model.actor_update_count)==100001
    assert learner.pid.total['n']==100001
    model=flatten_state([ag.model.state_dict(),ag.scale.state_dict(),learner.online.read.state_dict()])
    moments=flatten_state([ag.optim.state_dict(),ag.pi_optim.state_dict(),learner.online.opt.state_dict()])
    assert torch.isfinite(model).all() and torch.isfinite(moments).all()
    return dict(source=source,parent_stat=parent_stat(),actions=actions,pre_observation=before,
                post_observation=env.actor_observations().copy(),
                batch=[t.detach().cpu().clone() for t in (*batch,long) if t is not None],
                episode=sample['episode'].cpu(),ticks=sample['collection_world_step'].cpu(),
                total_rows=replay.total_rows,collector_count=col.total_committed_transitions,
                next_sampler=replay.rng.bit_generator.state,has_outcome=outcome is not None,
                pid=learner.pid.state_dict(),readout_updates=learner.online.updates,
                cuda_rng=torch.cuda.get_rng_state(),imagination_rng=learner.imagination_rng,
                model=model,moments=moments,loss=float(stats['total_loss']),
                readout_ce=float(stats['rd_ce']),readout_mse=float(stats['rd_mse']))


def write_reference(agent,learner,replay,env,col):
    if PROBE.exists():
        raise FileExistsError(PROBE)
    result=next_step(agent,learner,replay,env,col,source='retired_common')
    base.atomic_torch_save(result,PROBE)
    print('Disposable parent reference ready',flush=True)


def load_clone(check_gradients):
    base.enforce_strict_fp32(1,label='disposable_parent')
    spec=route_spec('B')
    saved=torch.load(PARENT,weights_only=False,mmap=True,map_location='cpu')
    assert saved['experiment']==EXPERIMENT and saved['group']=='common'
    assert saved['spec']==route_spec('common') and saved['gradient_updates']==100000
    assert saved['total_world_steps']==110000 and saved['calibration']['b_P']==B_P
    cfg0,_=cv4.load_spowl_cfg_and_safety(lr=spec['learning_rate'],compile_flag=True,seed=1)
    env=VehicleEnv(cfg0.drive_map_dir,16,1,cfg0.drive_workers,evaluation=False,route='Global')
    try:
        ag,cfg,_=create_agent(env.envs[0],'B',seed=1)
        col=Collector(env)
        rep=Replay(cfg,spec['recent_replay_rows'],env.max_steps,spec['mode'])
        learner=restore_agent(ag,spec,saved)
        rep.restore(saved['replay'])
        env.restore(saved['simulator'])
        col.restore(saved['collector'])
        base.restore_rng(saved['rng'])
        assert all(torch.equal(v.cpu(),saved['model'][k]) for k,v in ag.model.state_dict().items()
                   if torch.is_tensor(v) and not v.is_meta)
        assert learner.pid.state_dict()==saved['learner']['safety_course']
        assert rep.num_eps==saved['replay']['episodes'] and rep.total_rows==saved['replay_total_rows']
        assert rep.rng.bit_generator.state==saved['replay']['rng']
        assert rep._buffer._writer._cursor==rep.total_rows%rep.capacity
        assert np.array_equal(env.obs_all,saved['simulator']['obs_all'])
        assert col.total_committed_transitions==saved['replay_committed_transitions']
        assert torch.equal(torch.cuda.get_rng_state(),saved['rng']['cuda_rng'])
        assert torch.equal(learner.imagination_rng,saved['learner']['imagination_rng'])
        assert ag.optim.state and ag.pi_optim.state and learner.online.opt.state
        if check_gradients:
            # A read-only paired gradient check on identical real parent data.
            sampler=rep.rng.bit_generator.state
            stats=rep.sampled_windows,rep.recent_global_overlap,rep.recent_fallback_windows,rep.last_ages
            batch=rep._prepare_batch(rep.sample_updates(1)[0])
            comparison=paired(ag,learner,batch)
            rep.rng.bit_generator.state=sampler
            rep.sampled_windows,rep.recent_global_overlap,rep.recent_fallback_windows,rep.last_ages=stats
            base.restore_rng(saved['rng'])
        else:
            comparison=None
        return next_step(ag,learner,rep,env,col,source='clone'),comparison
    finally:
        env.close()


def compare(before,after):
    assert before['parent_stat']==after['parent_stat']==parent_stat()
    for key in ('actions','pre_observation','post_observation'):
        np.testing.assert_array_equal(before[key],after[key])
    for key in ('episode','ticks','cuda_rng','imagination_rng','batch'):
        torch.testing.assert_close(before[key],after[key],atol=0,rtol=0,equal_nan=True)
    for key in ('total_rows','collector_count','next_sampler','has_outcome','pid','readout_updates'):
        assert before[key]==after[key],key
    differences={}
    for key in ('model','moments','loss','readout_ce','readout_mse'):
        left,right=map(torch.as_tensor,(before[key],after[key]))
        torch.testing.assert_close(left,right,atol=1e-6,rtol=1e-6)
        differences[key]=float((left-right).abs().max())
    return differences


if __name__=='__main__':
    assert torch.cuda.device_count()==1
    assert (ROOT/'common/logs/complete.json').is_file()
    assert not PARENT.stat().st_mode & 0o222
    if PARENT_CHECK.exists():
        report=json.loads(PARENT_CHECK.read_text())
        assert report['pass'] and report['parent_stat']==parent_stat()
        print('Using existing parent verification',flush=True)
    else:
        if PROBE.exists():
            reference=torch.load(PROBE,map_location='cpu',weights_only=False)
        else:
            print('No live reference after interruption; comparing two independent restores',flush=True)
            reference,_=load_clone(False)
            gc.collect()
            torch.cuda.empty_cache()
        restored,gradient=load_clone(True)
        report=dict(source=str(PARENT),parent_stat=parent_stat(),reference=reference['source'],
                    comparison='temporary B continuation, one vector interaction, one eager diagnostic update',
                    disposable_updates=2,formal_updates=0,actors_and_observations_exact=True,
                    batch_and_rng_exact=True,pid_and_replay_exact=True,atol=1e-6,rtol=1e-6,
                    max_abs=compare(reference,restored),gradient=gradient,timestamp=base.now_iso())
        report['pass']=True
        base.atomic_write_json(PARENT_CHECK,report)
        print(json.dumps(report,ensure_ascii=False),flush=True)
