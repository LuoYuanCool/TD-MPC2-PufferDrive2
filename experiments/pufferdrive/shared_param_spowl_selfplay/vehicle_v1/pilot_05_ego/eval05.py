"""Deterministic first-life SDC driving against log replay, never imported by training."""
import argparse, csv, hashlib, json, os
from pathlib import Path
from time import perf_counter
from functools import lru_cache
import numpy as np
import torch
import env05
from policy05 import ROOT, START, STEPS, load_policy, path_for, policy_actions
from common_sp import EVAL_SEED, enforce_strict_fp32, atomic_write_json
from C_v9 import evaluate as fleet
env05.install()
SETS = ('fixed', 'independent', 'fresh')
M = ROOT.parent / 'manifests'
DT = .1

@lru_cache(None)
def digest(path):
    h=hashlib.blake2b(digest_size=16)
    with open(path,'rb') as fd:
        for buf in iter(lambda:fd.read(1048576),b''):
            h.update(buf)
    return h.hexdigest()

def roster(cohort):
    doc=json.loads((M/f'{cohort}.json').read_text())
    with (M/f'{cohort}.csv').open() as f: rec=list(csv.DictReader(f))
    assert not [r for r in rec if r['is_sdc']!=r['is_target']]
    active=[r for r in rec if r['is_sdc']=='True']
    idx={int(r['map_id']):r for r in active}
    assert len(idx)==len(active)==len(set(doc['map_ids']))==len(doc['scenes'])==256
    for e in doc['scenes']:
        r=idx[e['map_id']]
        assert (e['scenario_id'],e['target_track_id'],e['sdc_index'],1)==(
            r['scenario_id'],int(r['track_id']),int(r['entity_index']),int(r['type_id'])),e
    return doc,idx

def frame_metrics(motion, steer):
    # Project the realized change in world velocity onto the pre-action body frame.
    delta=np.diff(motion[:,2:4],axis=0)/DT
    yaw=motion[:-1,4]
    c,s=np.cos(yaw),np.sin(yaw)
    a=delta[:,0]*c+delta[:,1]*s
    b=-delta[:,0]*s+delta[:,1]*c
    return dict(long_acc=abs(a),lat_acc=abs(b),jerk=abs(np.diff(a,prepend=np.nan))/DT,
                steer_rate=abs(np.diff(steer,prepend=np.nan))/DT)

def info(env,i,expected):
    vehicle=env.slot_identity(i,0)
    scene=env.identity(i)
    ref=expected[vehicle['map_id']]
    assert scene['target_is_sdc'] and vehicle['is_target'] and scene['controlled_agents']==1
    assert (vehicle['scenario_id'],vehicle['track_id'],vehicle['entity_index'])==(
        ref['scenario_id'],int(ref['track_id']),int(ref['entity_index'])),(scene,ref)
    assert np.isclose(vehicle['start_goal_distance'],float(ref['initial_distance']),rtol=0,atol=.0002)
    assert scene['ppo_agents']==0 and len(env.background[i])==0
    objs=env.dump(i)
    assert len(objs)==scene['noncontrolled_agents']+1 and objs[0,3]==1
    assert not objs[1:,3].any() and len(set(objs[:,1]))==len(objs)
    assert np.all(objs[1:,4][np.isin(objs[1:,2],[1,2,3])]==1)
    goal=objs[0,18:20]
    assert np.isclose(np.linalg.norm(objs[0,6:8]-goal),vehicle['start_goal_distance'],atol=.0002,rtol=0)
    return dict(**vehicle,is_sdc=True,reset_event=int(env.reset_events[i,0]),
                replay_count=scene['native_replay_agents'],goal_x=goal[0],goal_y=goal[1],
                origin_x=env.origin[i,0],origin_y=env.origin[i,1],roster=' '.join(str(int(z)) for z in objs[:,0]))

def run_batch(agent,cfg,cohort,ids,expected,offset,call0):
    env=env05.VehicleEnv(cfg.drive_validation_dir,len(ids),EVAL_SEED,cfg.drive_workers,
                         map_ids=ids,evaluation=True,condition_mode='default',route='Global')
    try:
        n=len(ids)
        assert env.cfg['control_mode']=='control_sdc_only' and env.cfg['termination_mode']==0
        assert env.cfg['dt']==DT and env.cfg['goal_radius']==2 and env.max_steps==90
        assert np.all(env.active_mask[:,0]) and not np.any(env.active_mask[:,1:])
        assert np.all(env.conditions[:,0]==1) and list(env.maps)==ids
        meta=[info(env,i,expected) for i in range(n)]
        live=np.ones(n,bool)
        length=np.zeros(n,np.int32)
        motion=np.zeros((91,n,5),np.float64); motion[0]=env.motion()
        steer=np.zeros((90,n),np.float64)
        actions=np.zeros((90,n,2),np.float32)
        core=np.zeros((90,n,len(fleet.BASE_FIELDS)),np.float32)
        detail=np.zeros((90,n,len(fleet.FRAME_FIELDS)),np.float32)
        timings=[]
        for t in range(90):
            if not live.any(): break
            obs=env.actor_observations()[live,0]
            assert obs.shape==(live.sum(),1126) and np.isfinite(obs).all()
            assert (obs[:,-5:-2]==1).all()
            torch.manual_seed(EVAL_SEED+offset*1000+t)
            # The policy includes synchronous CPU action return. Batch latency includes copies.
            t0=perf_counter()
            act=policy_actions(agent,obs,deterministic=True)
            timings.append(((perf_counter()-t0)*1000,int(live.sum())))
            assert act.shape==(len(obs),2) and np.isfinite(act).all() and abs(act).max()<=1
            actions[t,live]=act
            a=np.zeros((n,env.cap,2),np.float32)
            a[live,0]=act
            out=env.step_all_agents(a,live)
            assert np.array_equal(out['step_mask'][:,0],live) and not out['step_mask'][:,1:].any()
            frame,more=fleet.capture_frame(out,env,a,'Global')
            core[t]=frame[:,0]; detail[t]=more[:,0]
            motion[t+1,live]=out['motion'][live]
            steer[t,live]=out['steer_rad'][live]
            assert np.allclose(np.linalg.norm(motion[t+1,live,2:4],axis=1),
                               out['kinematics']['speed_mps'][live,0],rtol=1.e-5,atol=1.e-5)
            length[live]+=1
            live &= ~(out['terminated'][:,0]|out['truncated'][:,0])
        assert not live.any() and env.bg_actions==0
        rows,frames=[],[]
        for i,d in enumerate(meta):
            k=int(length[i]); tr=detail[:k,i].astype(np.float64)
            fields=fleet.first_life(d,(1.,1.,1.),core[:k,i].astype(np.float64),DT)
            fleet.enrich_life(fields,tr,'Global',DT)
            fleet.frame_data(fields,tr,None,DT)
            e=tr[:,fleet.FRAME_FIELDS.index('event')].astype(np.int8)
            first=fields['first_incident_tick']
            event=0 if first<0 else int(e[first])
            f=frame_metrics(motion[:k+1,i],steer[:k,i])
            f.update(actor_ms=np.array(timings[:k])[:,0])
            assert np.allclose(np.linalg.norm(motion[1:k+1,i,:2]-[d['goal_x'],d['goal_y']],axis=1),
                               tr[:,fleet.FRAME_FIELDS.index('goal_distance_m')],rtol=1.e-5,atol=.001)
            row=dict(**d,cohort=cohort,first_event=event,first_col=event==1,first_off=event==2,
                     steps=k,first_incident_tick=first,completion=fields['route_completion'],
                     end_distance=fields['end_goal_distance'],long_stop=fields['long_stationary'],
                     speed=fields['average_speed'],km=fields['distance_m']/1000,return_ddr=fields['ddr_v4_return'],
                     native_return=fields['native_return'],safe=fields['safe_success'],
                     segments=fields['collision_events']+fields['offroad_events'],
                     **{a:fields[a] for a in ('starts_inside_goal_radius','success','incident','dnf',
                         'collision','offroad','timeout','collision_frames','offroad_frames','longest_stationary_s')},
                     **{a:float(np.nanmean(b)) if np.isfinite(b).any() else None for a,b in f.items()})
            row['out']='safe' if row['safe'] else 'incident' if row['incident'] else 'dnf'
            assert row['safe']+row['incident']+row['dnf']==1
            rows.append(row)
            frames.append(dict(vehicle_idx=np.full(k,offset+i),tick=np.arange(k),action=actions[:k,i],
                        event=e,pre=motion[:k,i],post=motion[1:k+1,i],steer=steer[:k,i],
                        call_idx=np.arange(call0,call0+k),batch_size=np.array(timings[:k])[:,1].astype(int),**f))
        return rows,frames,len(timings)
    finally:
        env.close()

def collect(agent,cfg,cohort,smoke=False):
    doc,expected=roster(cohort)
    assert Path(cfg.drive_validation_dir).resolve()==Path(doc['map_dir']).resolve()
    ids=doc['map_ids'][:3] if smoke else doc['map_ids']
    rows=[]; frames=[]; calls=0
    for offset in range(0,len(ids),16):
        rr,ff,n=run_batch(agent,cfg,cohort,ids[offset:offset+16],expected,offset,calls)
        rows.extend(rr); frames.extend(ff); calls+=n
    assert len({(r['scenario_id'],r['track_id']) for r in rows})==len(rows)==len(ids)
    return rows,{key:np.concatenate([r[key] for r in frames]) for key in frames[0]},calls

def execute(step,variant,cohorts,smoke):
    path=path_for(step,variant)
    enforce_strict_fp32(EVAL_SEED,label='WOMD')
    env05.install()
    src=env05.paths()
    ident=dict(step=step,variant=variant,weight=str(path),weight_id=digest(path),seed=EVAL_SEED,
               controller='SDC only',background='WOMD / vehicle_v1',preference=[1,1,1],planner=False,
               code={name:digest(ROOT/name) for name in ('build05.py','ego05.h','env05.py','eval05.py','policy05.py')})
    agent=None
    for c in cohorts:
        tic=perf_counter()
        tag=dict(ident,cohort=c,manifest=[digest(M/f'{c}.{s}') for s in ['csv','json']])
        out=ROOT/'eval/ego'/str(step)/c/variant
        if not smoke and out.exists():
            meta=json.loads((out/'summary.json').read_text())
            assert meta['identity']==tag and meta['n']==256 and all(digest(out/k)==v for k,v in meta['files'].items()),out
            print('cached',out); continue
        if agent is None:
            agent,cfg,counts=load_policy(path,step=step)
            assert not agent.model.training
            sc=agent.scale.value.item()
        rows,samples,calls=collect(agent,cfg,c,smoke)
        assert sc==agent.scale.value.item()
        outside=[r for r in rows if not r['starts_inside_goal_radius']]
        data=dict(identity=tag,**counts,paths=src,n=len(rows),calls=calls,frames=len(samples['tick']),
                  replay_entries=sum(r['replay_count'] for r in rows),n_safe=sum(r['safe'] for r in rows),
                  n_incident=sum(r['incident'] for r in rows),n_dnf=sum(r['dnf'] for r in rows),
                  n_outside=len(outside),safe_outside=sum(r['safe'] for r in outside),
                  obs_width=1126,action_range=[float(samples['action'].min()),float(samples['action'].max())],
                  seconds=perf_counter()-tic,device=torch.cuda.get_device_name(0))
        if smoke:
            atomic_write_json(ROOT/'reports/actor_short.json',dict(data,passed=True))
            print('R0 actor short test passed',data)
            return
        tmp=out.parent/(out.name+f'.tmp-{os.getpid()}')
        tmp.mkdir(parents=True)
        with (tmp/'vehicles.csv').open('w',newline='') as fp:
            w=csv.DictWriter(fp,fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)
        np.savez_compressed(tmp/'samples.npz',**samples)
        data['files']={k:digest(tmp/k) for k in ['vehicles.csv','samples.npz']}
        atomic_write_json(tmp/'summary.json',data)
        tmp.rename(out)
        print('saved',out,'safe',data['n_safe'],'outside',data['safe_outside'],len(outside),'seconds',round(data['seconds'],2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--step',type=int,required=True,choices=STEPS)
    p.add_argument('--variant',choices=['raw','ema'],default='raw')
    p.add_argument('--cohort',choices=SETS)
    p.add_argument('--short',action='store_true')
    x=p.parse_args()
    if x.short: assert (x.step,x.variant)==(330000,'raw')
    execute(x.step,x.variant,[x.cohort] if x.cohort else SETS,x.short)
