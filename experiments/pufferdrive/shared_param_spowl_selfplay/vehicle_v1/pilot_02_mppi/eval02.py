"""Closed-loop evaluation. All writes are inside pilot_02_mppi. Old readouts mandatory."""
from pathlib import Path
from time import perf_counter as clock
from dataclasses import replace
import sys,os,numpy as np,json,hashlib,csv,ctypes as ct,torch,argparse
ROOT=Path(__file__).resolve().parent
VEHICLE=ROOT.parent
P1=VEHICLE/'pilot_01'
SELFPLAY=VEHICLE.parent
from vehicle_v1.pilot_01 import evaluate as orig
from vehicle_v1.env import VehicleEnv,paths
from common_sp import EVAL_SEED, atomic_write_json, enforce_strict_fp32
from pilot_model import create_agent,policy_actions
from planner02 import Planner,CFG,PEN
from C_v11.readout import load_for_eval
fleet=orig.fleet
_check_scene=orig._check_scene
assert EVAL_SEED==CFG['evaluation_seed']
def digest(path):
    obj=hashlib.sha256()
    with open(path,'rb') as f:
        for piece in iter(lambda:f.read(2**20),b''): obj.update(piece)
    return obj.hexdigest()
def checkpoint(group,step):
    if group in ('B','D','Dplus'):
        assert step==300000 or group!='Dplus' and step in (280000,290000)
        return orig.checkpoint_path(group,step)
    assert group in ('T0','T1') and step in (310000,320000,330000)
    return ROOT/group/'checkpoints'/f'step-{step:08d}.pt'
def load_agent(group,step):
    path=checkpoint(group,step)
    saved=torch.load(path,weights_only=False,mmap=True,map_location='cpu')
    source='vehicle_v1/pilot_02_mppi' if group in ('T0','T1') else orig.EXPERIMENT
    assert (saved['experiment'],saved['group'],saved['spec']['seed'],saved['gradient_updates'],saved['readout']['updates'])==(source,group,1,step,step)
    ag,cfg,_=create_agent(saved['native_layout'],'B' if group=='B' else 'D',seed=1,compile_flag=False)
    ag.cfg=cfg=replace(cfg,work_dir=str(ROOT),drive_output=str(ROOT))
    ag.load(saved)
    ag.scale.load_state_dict(saved['scale'])
    ag.model.eval()
    assert ag.branch=='I' and ag.factor and ag.constrain_p and ag.mode=='fixed_length'
    assert np.isclose(float(ag.discount),.95) and np.isclose(float(ag.cost_discount),.997)
    read=load_for_eval(saved['readout'],ag.device)
    assert ag.scale.value.item()>0
    return ag,cfg,read

def amplitude(env):
    return (1.5*np.clip((env.init_distances-env.cfg['goal_radius'])/8.,0.,1.)).astype(np.float32)
def join(records):
    return {k:np.concatenate([r[k] for r in records]) for k in records[0]} if records else {}

def measure(env,actions):
    lib=ct.CDLL(str(ROOT/'build/geometry02.so'))
    f=lib.measure
    f.argtypes=[ct.c_void_p,ct.c_int,ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_void_p]
    f.restype=None
    pre=np.zeros((*actions.shape[:2],7),np.float32)
    f(env.ptrs,env.size,env.cap,ct.byref(env.ddr_params),actions.ctypes.data,pre.ctypes.data)
    return pre

def rollout(map_dir,maps,workers,agent,expected,planner,cohort,mode,scope,geometry=False):
    planning=[]; times=[]; all_actions=[]; checks=miss=0
    params = json.loads((SELFPLAY.parents[2] / 'tdmpc2/envs/ddr_v1.json').read_text())
    rows, records = [], []
    for offset in range(0, len(maps), 16):
        ids = maps[offset:offset + 16]
        env = VehicleEnv(map_dir, len(ids), EVAL_SEED, workers, map_ids=ids, evaluation=True,
                         condition_mode='default', route='Global')
        try:
            active = env.active_mask.astype(bool).copy()
            current, conditions = active.copy(), env.conditions.copy()
            assert np.all(conditions[active] == 1) and list(env.maps) == list(ids)
            identities = {(i, s): env.slot_identity(i, s) for i, s in zip(*np.nonzero(active))}
            for i in range(len(ids)):
                _check_scene(env, i, identities, expected)
            for (i, s), ident in identities.items():
                ident['reset_event'] = int(env.reset_events[i, s])
                assert ident['reset_event'] in (0, 1, 2)
                assert bool(ident['reset_event']) == bool(env.obs_all[i, s, 5])
            dt = float(env.cfg['dt'])
            assert np.isclose(dt, .1) and env.max_steps == 90
            lengths = np.zeros_like(active, dtype=np.int32)
            returns = np.zeros_like(lengths)
            shape = (env.max_steps, *active.shape)
            cells = np.empty((*shape, len(fleet.BASE_FIELDS)), np.float32)
            detail = np.empty((*shape, len(fleet.FRAME_FIELDS)), np.float32)
            clean=active.copy()
            amp=amplitude(env)
            saved_actions=np.zeros((len(ids),90,env.cap,2),np.float32)
            all_actions.append(saved_actions)
            target=np.zeros_like(active)
            target[np.arange(len(ids)),env.targets]=True
            g=np.zeros((*shape,9),np.float32) if geometry else None
            components = {}
            for tick in range(env.max_steps):
                lanes = current.any(axis=1)
                if not lanes.any():
                    break
                acted = active & lanes[:, None]
                actions = np.zeros((*active.shape, 2), np.float32)
                packed = env.actor_observations()
                if packed.shape[-1] != 1126 or not np.isfinite(packed[acted]).all():
                    raise ValueError('Invalid Actor input')
                torch.manual_seed(EVAL_SEED + offset * 1000 + tick)
                start=clock()
                start_gpu=torch.cuda.Event(enable_timing=True)
                end_gpu=torch.cuda.Event(enable_timing=True)
                start_gpu.record()
                actions[acted]=policy_actions(agent,packed[acted],deterministic=True)
                end_gpu.record();end_gpu.synchronize()
                base=actions.copy()
                eligible=current&clean&acted
                if scope=='target': eligible&=target
                t=dict(offset=offset,tick=tick,actor_n=int(acted.sum()),eligible=int(eligible.sum()),
                       actor_ms=(clock()-start)*1000,n=0,computed_rows=0,model_ms=0.,wall_ms=0.)
                if mode!='A' and eligible.any():
                    ix=np.nonzero(eligible)
                    keys=[(cohort,identities[i,s]['scenario_id'],identities[i,s]['track_id'],1,tick)
                          for i,s in zip(*ix)]
                    changed,data=planner.plan(packed[eligible],base[eligible],amp[eligible],keys,mode)
                    actions[eligible]=changed
                    data.update(lane=ix[0]+offset,slot=ix[1],tick=np.full(len(keys),tick,np.int16),
                                actor=base[eligible],executed=changed)
                    planning.append(data)
                    t.update(planner.last_timing)
                t['decision_ms']=(clock()-start)*1000
                t['actor_forward_ms']=start_gpu.elapsed_time(end_gpu)
                times.append(t)
                assert np.array_equal(actions[~eligible],base[~eligible])
                saved_actions[:,tick]=actions
                if geometry: g[tick,:,:,:7]=measure(env,actions)
                if not np.isfinite(actions).all() or np.any(np.abs(actions) > 1):
                    raise ValueError('Invalid continuous action')
                out = env.step_all_agents(actions, lanes)
                assert np.array_equal(out['step_mask'], acted)
                cells[tick], detail[tick] = fleet.capture_frame(out, env, actions, 'Global')
                for name, arr in out['reward_terms'].items():
                    if name not in components:
                        components[name] = np.zeros(active.shape, np.float64)
                    components[name][current] += arr[current]
                if geometry:
                    g[tick,:,:,7]=out['returned'].sum(1)[:,None]
                    g[tick,:,:,8]=out['return_collision']
                    miss+=int(((out['events']==2)&current&(g[tick,:,:,5]!=1)).sum())
                checks+=int(current.sum())
                clean &= out['events']==0
                lengths[current] += 1
                returns[current] += out["return_collision"][current].astype(np.int32)
                current &= ~(out['terminated'] | out['truncated'])
            if current.any():
                raise ValueError('Unclosed first lifecycle')
            for j, ((i, s), ident) in enumerate(identities.items()):
                n = int(lengths[i, s])
                ident["reentry_overlaps"] = int(returns[i, s])
                row = fleet.first_life(ident, conditions[i, s], cells[:n, i, s].astype(np.float64), dt)
                trace = detail[:n, i, s]
                fleet.enrich_life(row, trace, 'Global', dt)
                row.update({'component_' + key: float(v[i, s]) for key, v in components.items()})
                goal = row['component_goal']
                expected_bonus = params['goal_weight'] * np.clip(
                    (row['start_goal_distance'] - env.cfg['goal_radius']) / params['goal_ramp_m'], 0., 1.)
                if not np.isclose(goal, expected_bonus if row['safe_success'] else 0., rtol=1e-6, atol=1e-6):
                    raise ValueError(f'First-life terminal reward mismatch {ident}')
                if not np.isclose(sum(v[i, s] for v in components.values()), row['ddr_v4_return'], atol=1e-5):
                    raise ValueError(f'DDR-v4 components diverged {ident}')
                row.update(task_return=.99**(n - 1) if row['safe_success'] else 0.,
                           process_return=row['ddr_v4_return'] - goal, task_reward=goal,
                           process_discounted=row['ddr_v4_discounted'] - .95**(n - 1) * goal)
                rows.append(row)
                fleet.frame_data(row,trace,None,dt)
                ev=trace[:,fleet.FRAME_FIELDS.index('event')].astype(np.int8)
                first=row['first_incident_tick']
                row['first_event']=int(ev[first]) if first>=0 else 0
                assert (first>=0)==bool(row['collision'] or row['offroad'])
                act=saved_actions[i,:n,s]
                assert np.array_equal(act,trace[:,[fleet.FRAME_FIELDS.index('action_long'),fleet.FRAME_FIELDS.index('action_steer')]])
                item=dict(scenario_id=np.full(n,row['scenario_id']),track_id=np.full(n,row['track_id']),
                          tick=np.arange(n,dtype=np.int16),event=ev,action=act,steering=act[:,1],
                          speed=trace[:,fleet.FRAME_FIELDS.index('speed')],reached=trace[:,fleet.FRAME_FIELDS.index('reached')].astype(bool))
                if geometry:
                    pre=g[:n,i,s]
                    item.update(speed_pre=pre[:,0],edge_margin=pre[:,1],curvature=pre[:,2],neighbors=pre[:,3],
                                heading_change=pre[:,4],dual_hit=(ev==1)&(pre[:,5]==1),returned=pre[:,7],return_collision=pre[:,8])
                records.append(item)
        finally:
            env.close()
    if len({(r['scenario_id'], r['track_id']) for r in rows}) != len(rows):
        raise ValueError('Duplicate scenario/track IDs')
    return rows,join(records),np.concatenate(all_actions),join(planning),times,dict(checks=checks,miss=miss)

def files():
    libs=paths()
    return {str(p):digest(p) for p in (
        ROOT/'eval02.py',ROOT/'planner02.py',ROOT/'local02.py',ROOT/'run.sh',ROOT/'build/geometry02.so',
        ROOT/'configs/search.json',P1/'pilot_model.py',P1/'evaluate.py',P1/'configs/experiment.json',
        VEHICLE/'env.py',SELFPLAY/'C_v11/imagination.py',SELFPLAY/'C_v11/readout.py',SELFPLAY/'C_v9/evaluate.py',
        *(libs[k] for k in ['binding','bridge','snapshot','allocator','drive']))}

def check_csv(p,manifest):
    keys={(r['scenario_id'],t) for r in manifest['scenes'] for t in r['track_ids']}
    with open(p) as f: rows=list(csv.DictReader(f))
    if len(keys)!=len(rows) or {(r['scenario_id'],int(r['track_id'])) for r in rows}!=keys:
        raise RuntimeError(f'Invalid evaluation roster {p}')
    return rows

def old_compare(rows,old,frames):
    idx={(r['scenario_id'],int(r['track_id'])):r for r in old}
    fields=['agent_slot','map_id','start_goal_distance','reset_event','is_target','success','safe_success',
            'collision','offroad','episode_length','episode_cost','first_incident_tick','distance_m','ddr_v4_return',
            'native_return','average_speed','collision_frames','offroad_frames','route_completion']
    for r in rows:
        q=idx[r['scenario_id'],r['track_id']]
        for k in fields:
            if str(r[k])!=q[k] and not np.isclose(float(r[k]),float(q[k]),rtol=0,atol=1e-7):
                raise RuntimeError((r['scenario_id'],r['track_id'],k,r[k],q[k]))
    return {'vehicles':len(rows),'fields':fields}

def report_plan(p):
    if not p:return {}
    fields=['valid','accept','changed','delta','nonzero','overlap','pool_diff','pool_action_diff',
            'R_dr','R_dp','R_penalty','R_net','S_dr','S_dp','S_penalty','S_net','gap','penalty','base_jr','jr','base_jp','jp']
    r={k:float(p[k].astype(float).mean()) for k in fields}
    r.update(n=len(p['accept']),valid_n=int(p['valid'].sum()),fallback_n=int((~p['accept']).sum()),
             replacements=int(p['changed'].sum()),accepted_n=int(p['accept'].sum()),
             pool_S_up_risk_up=float(((p['S_net']>0)&(p['S_dp']>0)).mean()),
             chosen_S_up_risk_up=float(((p['s_score']>p['base_s_score'])&(p['jp']>p['base_jp'])).mean()),
             lost_best=float((p['gap']>0).mean()),
             delta_pct=np.percentile(p['delta'],[5,50,95,100]).tolist())
    return r

def run(group,step,cohort,mode,scope='all'):
    assert scope=='all' or (group,step,cohort,mode,scope)==('D',300000,'fixed','S','target')
    path=VEHICLE/'manifests'/(cohort+'.json')
    manifest=json.loads(path.read_text())
    ckpt=checkpoint(group,step)
    identity=dict(experiment='vehicle_v1/pilot_02_mppi' if group.startswith('T') else orig.EXPERIMENT,
        checkpoint=str(ckpt),weight_hash=digest(ckpt),group=group,step=step,cohort=cohort,
        manifest_hash=digest(path),mode=mode,scope=scope,background='same Actor' if scope=='target' else 'same rule',
        seed=1,eval_seed=EVAL_SEED,plan_seed=1,config_hash=digest(ROOT/'configs/search.json'),
        code=files(),route='Global',preference='default',torch=str(torch.__version__),gpu=torch.cuda.get_device_name(0))
    out=ROOT/'eval'/group/str(step)/cohort/(mode+'_'+scope)
    dest=out/'summary.json'
    if dest.exists():
        data=json.loads(dest.read_text())
        if data['identity']!=identity:raise RuntimeError(f'Incompatible cache {out}')
        check_csv(out/'vehicles.csv',manifest)
        assert all(digest(out/k)==v for k,v in data['checks'].items())
        print('verified',out);return
    if out.exists():raise RuntimeError(f'Partial path already exists: {out}')
    start=clock()
    precision=enforce_strict_fp32(EVAL_SEED,label='/'.join(out.parts[-4:]))
    torch.cuda.reset_peak_memory_stats()
    agent,cfg,read=load_agent(group,step)
    planner=Planner(agent,read)
    scale=float(agent.scale.value.item())
    assert Path(cfg.drive_validation_dir).resolve()==Path(manifest['map_dir']).resolve()
    maps=manifest['map_ids']
    expected={r['map_id']:r for r in manifest['scenes']}
    assert len(maps)==len(set(maps))==len(expected)==256
    geom=mode=='A' and step==300000
    rows,frames,actions,plan,times,diag=rollout(cfg.drive_validation_dir,maps,cfg.drive_workers,agent,expected,planner,cohort,mode,scope,geom)
    assert scale==float(agent.scale.value.item())
    old={}
    if geom:
        prior=orig.folder(group,step,cohort)
        old=old_compare(rows,check_csv(prior/'default_actor_all_vehicles.csv',manifest),frames)
        if (prior/'matched_events.npz').exists():
            with np.load(prior/'matched_events.npz') as fp:
                for k in ('action','scenario_id','track_id','tick','event','reached'):assert np.array_equal(fp[k],frames[k]),k
                old['matched_frames']=len(frames['event'])
    if mode!='A':
        assert len(plan['accept'])==sum(t['eligible'] for t in times) and plan['changed'].any()
        assert np.array_equal(actions[plan['lane'],plan['tick'],plan['slot']],plan['executed'])
    pop={'all_agents':rows,'long':[r for r in rows if r['start_goal_distance']>=100],
         'target':[r for r in rows if r['is_target']],
         'outside_target':[r for r in rows if r['is_target'] and not r['starts_inside_goal_radius']]}
    data=dict(identity=identity,precision=precision,scale=scale,risk_cost_raw=scale*PEN,
              geometry=diag,old_reproduction=old,planner=report_plan(plan),gpu_peak_mb=torch.cuda.max_memory_allocated()/2**20,
              summaries={k:orig.summarize(v) for k,v in pop.items()})
    for r in rows:
        for k in fleet.LEGACY_PLACEHOLDERS:r.pop(k,None)
    stage=out.parent/(out.name+f'.tmp-{os.getpid()}')
    stage.mkdir(parents=True)
    np.save(stage/'actions.npy',actions)
    np.savez_compressed(stage/'frames.npz',**frames)
    if plan:np.savez_compressed(stage/'planning.npz',**plan)
    for name,v in (('vehicles',rows),('latency',times)):
        with open(stage/(name+'.csv'),'w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(v[0]));w.writeheader();w.writerows(v)
    check_csv(stage/'vehicles.csv',manifest)
    data['checks']={p.name:digest(p) for p in stage.iterdir()}
    data['seconds']=clock()-start
    atomic_write_json(stage/'summary.json',data)
    stage.rename(out)
    print(out,round(data['seconds'],1),data['summaries']['all_agents']['n_safe_success'],len(rows),data['planner'].get('replacements',0),diag)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--group',required=True)
    a.add_argument('--step',type=int,required=True)
    a.add_argument('--cohort',choices=orig.COHORTS,default='fixed')
    a.add_argument('--mode',choices=['A','R','S'],default='A')
    a.add_argument('--scope',choices=['all','target'],default='all')
    run(**vars(a.parse_args()))
