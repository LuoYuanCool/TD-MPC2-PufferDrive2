"""Single-motorist, first-action interventions at native pre-action snapshots.

Only run through ./run.sh. No learning. Outputs stay in interventions/.
"""
from pathlib import Path
from collections import Counter, defaultdict
import csv
import gzip
import pickle
import json
import os
import argparse
import hashlib
import time
import itertools
from types import SimpleNamespace
import numpy as np
import torch
from eval02 import (ROOT, VEHICLE, EVAL_SEED, VehicleEnv, Planner, amplitude, policy_actions,
                    load_agent, enforce_strict_fp32, digest, checkpoint)
from all_agents_env import ARRAYS, native_copy, rng_copy

OUTPUT = ROOT / 'interventions'
LEADS = (5, 3, 10, 2, 0)
LANE = ('obs_all','ddr_lives','conditions','life_ordinal','previous_event',
        'initial_speeds','v_base','reset_events')
CANDIDATES = ('B','D','BD','DB','R','S','S_best','S_mean')
CHUNK = 16


def dump(path, content):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(path.suffix + f'.partial_{os.getpid()}')
    if path.suffix == '.gz':
        with gzip.open(tmp, 'wb', compresslevel=2) as out:
            pickle.dump(content, out, protocol=5)
    else:
        tmp.write_text(json.dumps(content, indent=1, ensure_ascii=False, allow_nan=False)+'\n')
    if path.exists():
        raise FileExistsError(path)
    tmp.rename(path)


def verify_labels():
    """Exercise the same TD and direct terminal labels as the trained task heads."""
    from C_v7.cv7_replay import _outcome
    from C_v8.cv8_model import task_target, legal
    from tensordict import TensorDict
    packed = torch.zeros(4,9)
    packed[:,5] = 1
    packed[:,0] = torch.tensor([1,1,1,0])
    packed[:,7] = torch.tensor([1,2,0,0])
    packed[:,3] = torch.tensor([0,0,1,1])
    ag = SimpleNamespace(mode='fixed_length', bins=torch.arange(93),
                         goal_weights=.99**torch.arange(90),
                         predictions=lambda z,a,k: torch.zeros((5,len(z),93)))
    y = task_target(ag, torch.zeros(4,2), torch.zeros(4,2), packed)
    assert y.argmax(-1).tolist() == [90,91,0,92]
    assert legal(ag,torch.tensor([[1./90]])).nonzero()[:,1].tolist() == [0,90,91,92]
    for x in (1,2):
        td = TensorDict(dict(event=torch.tensor([0,0,x,3-x]), terminated=torch.tensor([0,0,1,1]),
                  action=torch.zeros(4,2), obs=torch.zeros(4,3), condition=torch.ones(4,3),
                  task_clock=torch.ones(4,2), collection_world_step=torch.arange(4)), batch_size=[4])
        assert _outcome(td)[2].tolist() == [89+x,89+x]
        assert (td['event'].cumsum(0)==0)[:-1].tolist() == [True,True,False]
    return dict(decisive_labels=y.argmax(-1).tolist(), before_action_clean=[1,1,0],
                references=['C_v7/cv7_replay.py::_outcome,Replay.add,_prepare_batch',
                            'C_v8/cv8_model.py::task_target,legal','C_v9/cv9_model.py::_update_world_model_only'])


def source_dir(name):
    return ROOT/'eval'/name/'300000/fixed/A_all'


def id_of(row):
    return str(row['scenario_id']), int(row['track_id'])


def traces(name):
    d = source_dir(name)
    with (d/'vehicles.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    assert len(rows)==len(set(map(id_of,rows)))==1462
    with np.load(d/'frames.npz',allow_pickle=False) as data:
        fields = {k:data[k] for k in ('event','reached','tick','track_id','scenario_id','curvature','action')}
    pos = 0
    out = {}
    for row in rows:
        key = id_of(row)
        n = int(row['episode_length'])
        f = {k:v[pos:pos+n] for k,v in fields.items()}
        assert np.array_equal(f['tick'],np.arange(n))
        assert (f['track_id']==key[1]).all() and (f['scenario_id'].astype(str)==key[0]).all()
        hit = np.flatnonzero(f['event'])
        t = int(hit[0]) if len(hit) else -1
        clean_success = t < 0 and bool(f['reached'][-1])
        off = bool((f['event']==2).any())
        assert clean_success==(row['safe_success'] in ('True','1','1.0'))
        assert off==(row['offroad'] in ('True','1','1.0'))
        first = int(f['event'][t]) if t>=0 else 0
        assert first==int(row['first_event'])
        out[key] = dict(scenario_id=key[0], track_id=key[1], agent_slot=int(row['agent_slot']),
                        map_id=int(row['map_id']), start=float(row['start_goal_distance']),
                        length=n, safe=clean_success, off=off, t=t, first=first, f=f)
        pos+=n
    assert pos==len(fields['event'])
    return out


def matched(cars, other, source):
    """Greedy without replacement. Time matches exactly if possible.

    Use the local curvature profile available BEFORE t-5 and the actual task length.
    """
    assert set(cars)==set(other)
    cases = [x for k,x in cars.items() if x['off'] and not other[k]['off']]
    clean = [x for x in cases if x['first']==2]
    safe = [x for x in cars.values() if x['safe']]
    used, selected, losses = set(), [], []
    for x in cases:
        losses.append(dict(scenario_id=x['scenario_id'], track_id=x['track_id'], first=x['first'],
                           source=source, t=x['t'], n_steps=x['length'], status='eligible' if x['first']==2
                           else 'prior_collision'))
    def curve(x,t):
        return float(x['f']['curvature'][max(0,t-5)])
    for j,x in enumerate(sorted(clean, key=lambda r:(-r['t'],id_of(r)))):
        def distance(y):
            t = min(y['length']-1,x['t'])
            loss = abs(np.log1p(100*curve(x,x['t']))-np.log1p(100*curve(y,t)))
            loss += abs(np.log1p(x['start'])-np.log1p(y['start']))
            return (x['t']-t, (x['start']>=100)!=(y['start']>=100), loss, id_of(y))
        y = min((a for a in safe if id_of(a) not in used), key=distance)
        used.add(id_of(y))
        ty = min(y['length']-1,x['t'])
        for name,r,t in (('case',x,x['t']),('control',y,ty)):
            selected.append(dict(source=source, sample=name, pair=j, t=t, curvature=curve(r,t),
                                 **{k:r[k] for k in ('map_id','scenario_id','track_id','agent_slot','start','length')}))
    return selected, losses


def states(selected):
    rows=[]
    for x in selected:
        for lead in LEADS:
            tick=x['t']-lead
            sid=f"{x['source']}.{x['sample']}.{x['pair']}.{lead}"
            rows.append(dict(**x, lead=lead,tick=tick,state=sid,
                             status='pending' if tick>=0 else 'history_short'))
    return rows


def open_env(manifest,maps):
    env = VehicleEnv(manifest['map_dir'],len(maps),EVAL_SEED,1,map_ids=maps,evaluation=True,
                     condition_mode='default',route='Global')
    assert list(env.maps)==list(maps) and env.max_steps==90 and env.cfg['action_type']=='continuous'
    assert env.cfg['dynamics_model']=='classic' and np.isclose(env.cfg['dt'],.1)
    return env


def capture(env,i,act):
    return dict(scene=native_copy(env.ptrs[i]), arrays={k:getattr(env.envs[i],k).copy() for k in ARRAYS},
                fields={k:getattr(env,k)[i].copy() for k in LANE}, libc=rng_copy(), actions=act[i].copy(),
                ticks=int(env.ticks[i]), seed=env.seed, active=env.active_mask[i].copy(),
                track_ids=env.track_ids[i].copy(), map_id=int(env.maps[i]), rng=env.rng.bit_generator.state,
                map_rng=env.map_rng.bit_generator.state, preference_rng=env.preference_rng.bit_generator.state)


def restore(env,refs):
    for i,x in enumerate(refs):
        a=x['snap']
        assert env.maps[i]==a['map_id'] and np.array_equal(env.track_ids[i],a['track_ids'])
        assert np.array_equal(env.active_mask[i],a['active'])
        assert env.track_ids[i,x['agent_slot']]==x['track_id']
        assert env.slot_identity(i,x['agent_slot'])['scenario_id']==x['scenario_id']
        native_copy(env.ptrs[i],a['scene'])
        for k,v in a['arrays'].items():
            getattr(env.envs[i],k)[:]=v
        for k,v in a['fields'].items():
            getattr(env,k)[i]=v
        env.envs[i].tick=env.ticks[i]=a['ticks']
        assert a['ticks']==x['tick'] and env.life_ordinal[i,x['agent_slot']]==1
    # The deterministic validation mode never redraws preferences or replaces maps.
    # The native CPU simulator does not draw rand during continuous action stepping.
    for k in ('rng','map_rng','preference_rng'):
        getattr(env,k).bit_generator.state=refs[0]['snap'][k]
    rng_copy(refs[0]['snap']['libc'])


def check_actions(a):
    if not np.isfinite(a).all() or (np.abs(a)>1).any():
        raise ValueError('Invalid classic controls')


def reconstruct(ag, manifest, maps, source, offset, cars=None, rows=None, acts=None):
    """Verify the original A_actor closed loop, matching full lane and slot order."""
    checking = cars is None
    env = open_env(manifest,maps)
    try:
        active=env.active_mask.astype(bool)
        current=active.copy()
        amp=amplitude(env)
        if checking:
            # Predeclared training portion only. Exercise one turnover and a second slot.
            rows=[]
        lanes={int(mid):i for i,mid in enumerate(maps)}
        failures = defaultdict(set)
        wanted=defaultdict(list)
        for x in rows:
            if x['status']=='pending':
                wanted[x['tick']].append(x)
        captured=[]
        memo={}
        if checking:
            originals={}
        n_acts=0
        for k in range(90):
            live=current.any(axis=1)
            if not live.any():
                break
            acted=active & live[:,None]
            a=np.zeros((*active.shape,2),np.float32)
            obs=env.actor_observations()
            torch.manual_seed(EVAL_SEED+offset*1000+k)
            a[acted]=policy_actions(ag,obs[acted],deterministic=True)
            check_actions(a)
            n_acts+=int(acted.sum())
            if checking and k==2:
                for i in np.flatnonzero(live)[:4]:
                    slots=np.flatnonzero(current[i] & (env.previous_event[i]==0))
                    if not len(slots):
                        continue
                    s=int(slots[0])
                    identity=env.slot_identity(i,s)
                    ref=dict(map_id=int(maps[i]),track_id=identity['track_id'],scenario_id=identity['scenario_id'],
                             source=source,agent_slot=s,sample='train',pair=int(i),start=float(identity['start_goal_distance']),
                             tick=k,t=k+5,lead=5,state=f"{source}.train.{i}",status='pending')
                    originals[id_of(ref)]=dict(f=defaultdict(list))
                    rows.append(ref)
                    wanted[k].append(ref)
            if not checking:
                for i in np.flatnonzero(live):
                    if not np.array_equal(a[i,active[i]],acts[i,k,active[i]]):
                        failures[i].add('base_action_mismatch')
                        a[i,active[i]]=acts[i,k,active[i]]
                check_actions(a)
            for i in np.flatnonzero(live):
                n=int(env.active_counts[i])
                memo[(int(maps[i]),k)]=(obs[i,:n].copy(),a[i,:n].copy())
            for x in wanted[k]:
                i,s=lanes[x['map_id']],x['agent_slot']
                if not current[i,s]:
                    x['status']='not_live'
                    continue
                assert x['track_id']==env.track_ids[i,s] and env.life_ordinal[i,s]==1
                assert abs(x['start']-env.init_distances[i,s])<1e-4
                captured.append(dict(**x,amp=float(amp[i,s]),snap=capture(env,i,a),obs=obs[i,s].copy(),ix=i))
            out=env.step_all_agents(a,live)
            if checking:
                for x in captured:
                    i,s=x['ix'],x['agent_slot']
                    if current[i,s]:
                        f=originals[id_of(x)]['f']
                        for name,val in (('event',out['events'][i,s]),('reached',out['reached'][i,s]),('action',a[i,s].copy())):
                            f[name].append(val)
            current &= ~(out['terminated'] | out['truncated'])
        assert not current.any()
        for x in captured:
            if checking:
                y=originals[id_of(x)]
                y['length']=len(y['f']['event'])+x['tick']
                y['f']={key:np.asarray([np.zeros_like(v[0])]*x['tick']+v) for key,v in y['f'].items()}
                x['length']=y['length']
                x['ref']=y
            else:
                x['ref']=cars[id_of(x)]
            if x['ix'] in failures:
                x['status']='|'.join(sorted(failures[x['ix']]))
        for x in rows:
            if x['status']=='pending' and not any(y['state']==x['state'] for y in captured):
                x['status']='missing_snapshot'
        return captured,memo,dict(reference_actor_queries=n_acts,reference_scene_steps=int(env.measured_world_steps))
    finally:
        env.close()


def fork(env,ag,refs,memo,first,enabled,baseline,counter):
    """Apply exactly one action. Every vehicle uses the source Actor on its current obs.
    Exact hits on the original input reuse the previous deterministic Actor inference.
    """
    restore(env,refs)
    N=len(refs)
    slots=np.array([x['agent_slot'] for x in refs])
    agent_idx=np.arange(N),slots
    assert np.array_equal(env.actor_observations()[agent_idx],np.stack([x['obs'] for x in refs]))
    act=np.stack([x['snap']['actions'] for x in refs])
    act[agent_idx]=first
    active=env.active_mask.astype(bool)
    live=np.asarray(enabled,dtype=bool).copy()
    original=live.copy()
    remaining=90-min(x['tick'] for x in refs)
    events=np.zeros((N,remaining),np.uint8)
    reached=np.zeros((N,remaining),bool)
    steps=np.zeros(N,int)
    reward=np.zeros((N,remaining),float)
    speeds=np.zeros_like(reward)
    residual=np.zeros_like(reward)
    failures=defaultdict(set)
    for k in range(remaining):
        if not live.any():
            break
        if k:
            obs=env.actor_observations()
            refresh=active & live[:,None]
            act=np.zeros_like(act)
            for i in np.flatnonzero(live):
                x=refs[i]
                ref=memo.get((x['map_id'],x['tick']+k))
                if ref is not None:
                    same=(ref[0]==obs[i,:len(ref[0])]).all(axis=1)
                    refresh[i,:len(same)]=~same
                    act[i,:len(same)]=ref[1]
                if baseline and refresh[i].any():
                    failures[i].add('restored_observation')
            if refresh.any():
                act[refresh]=policy_actions(ag,obs[refresh],deterministic=True)
            counter['changed_input_actor_calls']+=int(refresh.sum())
        check_actions(act)
        out=env.step_all_agents(act,live)
        counter['baseline_scene_steps' if baseline else 'intervention_scene_steps']+=int(live.sum())
        counter['baseline_vehicle_steps' if baseline else 'intervention_vehicle_steps']+=int(out['step_mask'].sum())
        events[live,k]=out['events'][agent_idx][live]
        reached[live,k]=out['reached'][agent_idx][live]
        reward[live,k]=out['rewards_ddr'][agent_idx][live]
        speeds[live,k]=out['kinematics']['speed_mps'][agent_idx][live]
        residual[live,k]=out['kinematics']['goal_distance_m'][agent_idx][live]
        if baseline:
            for i in np.flatnonzero(live):
                x=refs[i]
                t=x['tick']+k
                f=x['ref']['f']
                if t>=len(f['event']):
                    failures[i].add('restored_lifetime')
                    continue
                if not np.array_equal(act[i,slots[i]],f['action'][t]):
                    failures[i].add('restored_action')
                if f['event'][t]!=events[i,k] or f['reached'][t]!=reached[i,k]:
                    failures[i].add('restored_event')
        steps[live]+=1
        live &= ~(out['terminated'][agent_idx] | out['truncated'][agent_idx])
    assert not live.any()
    results=[]
    for i,x in enumerate(refs):
        if not original[i]:
            results.append(None)
            continue
        n=int(steps[i])
        if baseline:
            if n+x['tick']!=x['ref']['length']:
                failures[i].add('restored_length')
            if failures[i]:
                x['status']='|'.join(sorted(failures[i]))
                results.append(None)
                continue
            x['status']='verified'
        result={'steps':n,'reward':float(reward[i,:n].sum()),'event_trace':''.join(map(str,events[i,:n]))}
        for name,limit in (('1',1),('3',3),('10',10),('end',90)):
            h=min(n,limit)
            ev=events[i,:h]
            t=np.flatnonzero(ev)
            inc=int(ev[t[0]]) if len(t) else 0
            success=bool(reached[i,:h].any())
            outcome=('hit' if inc==1 else 'off') if inc else 'safe' if success else 'timeout' if h==n else 'driving'
            result.update({f'event_{name}':inc,f'reached_{name}':success,f'outcome_{name}':outcome,
                           f'residual_{name}':float(residual[i,h-1]),f'speed_{name}':float(speeds[i,:h].mean()),
                           f'off_{name}':bool((ev==2).any()),f'hit_{name}':bool((ev==1).any())})
        result['first_tick']=int(x['tick']+np.flatnonzero(events[i])[0]) if events[i].any() else -1
        result['off_tick']=int(x['tick']+np.flatnonzero(events[i]==2)[0]) if (events[i]==2).any() else -1
        results.append(result)
    return results


def options(agents,planner,cohort,refs,cost):
    """Compute prespecified sources, exact first-action aliases and separate sequence scores."""
    n=len(refs)
    obs=np.stack([x['obs'] for x in refs])
    base=np.stack([x['snap']['actions'][x['agent_slot']] for x in refs])
    amp=np.array([x['amp'] for x in refs],np.float32)
    keys=[(cohort,x['scenario_id'],x['track_id'],1,x['tick']) for x in refs]
    src=refs[0]['source']
    alt='D' if src=='B' else 'B'
    actors={src:base,alt:policy_actions(agents[alt],obs,True)}
    candidates=dict(**actors,BD=np.column_stack([actors['B'][:,0],actors['D'][:,1]]),
                    DB=np.column_stack([actors['D'][:,0],actors['B'][:,1]]))
    seqs={}
    stats=[]
    for mode in ('R','S'):
        action,d=planner.plan(obs,base,amp,keys,mode=mode,details=True)
        cost['planner_calls']+=n
        cost['planner_candidate_latent_steps']+=n*384
        cost['planner_padded_latent_steps']+=int(planner.last_timing['computed_rows'])*384
        cost['rescore_padded_latent_steps']+=int(planner.last_timing['computed_rows'])*9
        cost['planner_rescore_latent_steps']+=n*9
        cost['planner_model_ms']+=float(planner.last_timing['model_ms'])
        cost['planner_wall_ms']+=float(planner.last_timing['wall_ms'])
        assert np.array_equal(action,d['chosen_seq'][:,0])
        assert np.array_equal(base,d['baseline_seq'][:,0])
        for i,x in enumerate(refs):
            stats.append(dict(state=x['state'],mode=mode,**{k:v[i].item() for k,v in d.items() if v.ndim==1}))
        candidates[mode]=action
        seqs[mode]=d['chosen_seq']
        for origin,kind in (('best','best_seq'),('mean','mean_seq')):
            seqs[mode+'_'+origin]=d[kind]
            if mode=='S':
                candidates[mode+'_'+origin]=d[kind][:,0]
        seqs['baseline']=d['baseline_seq']
    sequences=[]
    for name,v in seqs.items():
        check_actions(v)
        pred=planner.evaluate(obs,v,amp)
        cost['diagnostic_sequence_latent_steps']+=n*3
        for i,x in enumerate(refs):
            sequences.append(dict(state=x['state'],sequence=name,**{f'a{t}_{j}':float(v[i,t,j])
                for t in range(3) for j in range(2)},**{k:pred[k][i].item() for k in pred}))
    opts=[]
    for i,x in enumerate(refs):
        ids={}
        for name in (src,*[m for m in CANDIDATES if m!=src]):
            act=tuple(map(float,candidates[name][i]))
            ids.setdefault(act,[]).append(name)
        opts.append([dict(state=x['state'],candidate=j,sources='|'.join(alias),
                  accel=a[0],steer=a[1],accel_mps2=4*a[0],steer_rad=a[1])
                  for j,(a,alias) in enumerate(ids.items())])
    ix=np.repeat(np.arange(n),list(map(len,opts)))
    flat=list(itertools.chain.from_iterable(opts))
    first=np.array([(v['accel'],v['steer']) for v in flat],np.float32)
    check_actions(first)
    pred=planner.evaluate(obs[ix],first,amp[ix])
    assert all(np.isfinite(v).all() for v in pred.values())
    np.testing.assert_allclose(pred['window']+pred['tail'],pred['jp'],atol=1e-6)
    cost['diagnostic_first_action_latent_steps']+=len(flat)*3
    for j,v in enumerate(flat):
        v.update({k:pred[k][j].item() for k in pred})
    return opts,stats,sequences


def interventions(agents,planner,m,refs,memo,cost):
    """Reproduce each state before any alternative is allowed. Keep same slot for all forks."""
    if not refs:
        return [],[],[]
    env=open_env(m,[x['map_id'] for x in refs])
    try:
        ag=agents[refs[0]['source']]
        base=np.stack([x['snap']['actions'][x['agent_slot']] for x in refs])
        outcomes=fork(env,ag,refs,memo,base,[True]*len(refs),True,cost)
        valid=[i for i,x in enumerate(refs) if x['status']=='verified']
        if not valid:
            return [],[],[]
        opts,stats,sequences=options(agents,planner,m['cohort'],[refs[i] for i in valid],cost)
        for j,i in enumerate(valid):
            opts[j][0].update(outcomes[i])
        for index in range(1,max(map(len,opts))):
            first=base.copy()
            enabled=np.zeros(len(refs),bool)
            for j,i in enumerate(valid):
                if len(opts[j])>index:
                    enabled[i]=True
                    first[i]=(opts[j][index]['accel'],opts[j][index]['steer'])
            result=fork(env,ag,refs,memo,first,enabled,False,cost)
            for j,i in enumerate(valid):
                if enabled[i]:
                    opts[j][index].update(result[i])
        return list(itertools.chain.from_iterable(opts)),stats,sequences
    finally:
        env.close()


def info(x):
    return {k:v for k,v in x.items() if k not in ('obs','ref','snap','ix')}


def part(agents,planner,m,source,offset,rows=None,cars=None,acts=None):
    tic=time.monotonic()
    maps=m['map_ids'][offset:offset+16]
    cf,memo,count=reconstruct(agents[source],m,maps,source,offset,cars,rows,acts)
    count=Counter(count)
    data=dict(actions=[],plans=[],sequences=[])
    good=[x for x in cf if x['status']=='pending']
    for j in range(0,len(good),CHUNK):
        cases,plans,seq=interventions(agents,planner,m,good[j:j+CHUNK],memo,count)
        data['actions'].extend(cases)
        data['plans'].extend(plans)
        data['sequences'].extend(seq)
    by_state={x['state']:info(x) for x in cf}
    data['states']=[by_state.get(x['state'],x) for x in rows] if rows is not None else list(by_state.values())
    assert all(x['status']!='pending' for x in data['states'])
    count['wall_s']=time.monotonic()-tic
    data['cost']=dict(count)
    snapshots={x['state']:dict(info=info(x),snap=x['snap'],obs=x['obs']) for x in cf}
    return data,snapshots


def identity(smoke):
    files=[Path(__file__).resolve(),ROOT/'configs/search.json',ROOT/'planner02.py',VEHICLE/'build/native/drive.h',
           VEHICLE/'build/native/native_state.so',VEHICLE/'build/native/ddr_bridge_all.so',
           VEHICLE/'manifests'/('train.json' if smoke else 'fixed.json'),
           *[checkpoint(g,300000) for g in ('B','D')]]
    if not smoke:
        files.append(ROOT/'eval02.py')
        files.extend(source_dir(g)/n for n in ('vehicles.csv','frames.npz','actions.npy') for g in ('B','D'))
    return dict(step=300000,seed=1,eval_seed=EVAL_SEED,
                selection='training check' if smoke else 'fixed A unique off road and matched controls',
                inputs={str(p.relative_to(VEHICLE)):digest(p) for p in files})


@torch.no_grad()
def main(check,groups):
    enforce_strict_fp32(EVAL_SEED,label='intervention')
    cohort='train' if check else 'fixed'
    manifest=json.loads((VEHICLE/'manifests'/f'{cohort}.json').read_text())
    assert manifest['cohort']==cohort
    meta=identity(check)
    meta['labels']=verify_labels()
    # The archived run completed its rollouts before the analysis import collided
    # with C_v8/intervention_stats.py. Reuse only if all simulation functions,
    # all other source inputs, both weights, manifests and A data still match.
    archive=OUTPUT/'fixed'/'e71b8a82dd3d2c45'/'intervention.as_run.py'
    if archive.is_file():
        import ast
        def rollout_code(path):
            src=ast.parse(path.read_text())
            return [ast.dump(node) for node in src.body
                    if not isinstance(node,ast.If) and getattr(node,'name','') not in ('main','summarize_local')]
        if rollout_code(archive)==rollout_code(Path(__file__)):
            prior=dict(meta,inputs={**meta['inputs'],'pilot_02_mppi/intervention.py':digest(archive)})
            original=OUTPUT/('short' if check else 'fixed')
            old=original/hashlib.sha256(json.dumps(prior,sort_keys=True).encode()).hexdigest()[:16]
            if (old/'identity.json').exists() and all(
                    (old/f'{g}.json' if check else old/g/'done.json').exists() for g in groups):
                assert json.loads((old/'identity.json').read_text())==prior
                print('Completed rollouts reused',old)
                if not check and all((old/g/'done.json').exists() for g in ('B','D')):
                    summarize_local(old)
                return
    version=hashlib.sha256(json.dumps(meta,sort_keys=True).encode()).hexdigest()[:16]
    root=OUTPUT/('short' if check else 'fixed')/version
    root.mkdir(parents=True,exist_ok=True)
    if (root/'identity.json').exists():
        assert meta==json.loads((root/'identity.json').read_text())
    else:
        dump(root/'identity.json',meta)
    print('intervention directory',root)
    inputs={g:load_agent(g,300000) for g in ('B','D')}
    agents={g:v[0] for g,v in inputs.items()}
    if not check:
        traces_all={g:traces(g) for g in ('B','D')}
    for source in groups:
        planner=Planner(agents[source],inputs[source][2])
        if check:
            name=root/f'{source}.json'
            if name.exists():
                print('reuse',name)
                continue
            res,_=part(agents,planner,manifest,source,0)
            assert len(res['states'])>=1 and all(x['status']=='verified' for x in res['states'])
            assert all(o['event_trace'] and len(o['event_trace'])==o['steps'] for o in res['actions'])
            assert all(len(set(v for a in res['actions'] if a['state']==x['state']
                               for v in a['sources'].split('|')))==8 for x in res['states'])
            dump(name,res)
            print('PASS',source,len(res['states']),len(res['actions']),res['cost'])
            continue
        cars=traces_all[source]
        selected,losses=matched(cars,traces_all['B' if source=='D' else 'D'],source)
        selected_states=states(selected)
        folder=root/source
        if not (folder/'selection.json').exists():
            dump(folder/'selection.json',dict(selected=selected,losses=losses))
        acts=np.load(source_dir(source)/'actions.npy',mmap_mode='r')
        assert acts.shape==(256,90,32,2)
        for offset in range(0,256,16):
            maps=manifest['map_ids'][offset:offset+16]
            rows=[x for x in selected_states if x['map_id'] in maps]
            name=folder/f'part_{offset:03d}.json'
            snap=folder/f'snapshot_{offset:03d}.pkl.gz'
            if not rows:
                continue
            if name.exists() and snap.exists():
                assert {x['state'] for x in json.loads(name.read_text())['states']}=={x['state'] for x in rows}
                print('reuse',name)
                continue
            res,snapshots=part(agents,planner,manifest,source,offset,rows,cars,acts[offset:offset+16])
            if not snap.exists():
                dump(snap,snapshots)
            dump(name,res)
            print(source,offset,dict(Counter(x['status'] for x in res['states'])),
                  len(res['actions']),round(res['cost']['wall_s'],2),'s')
        if not (folder/'done.json').exists():
            dump(folder/'done.json',dict(n=len(selected_states)))
    if not check and all((root/g/'done.json').exists() for g in ('B','D')):
        summarize_local(root)


def summarize_local(root):
    import runpy
    runpy.run_path(str(ROOT/'intervention_stats.py'))['summarize'](root)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--groups',nargs='+',choices=('B','D'),default=['B','D'])
    args=parser.parse_args()
    main(args.check,args.groups)
