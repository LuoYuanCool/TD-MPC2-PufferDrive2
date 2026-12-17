from vehicle_v1.env import ROOT, VehicleEnv, native, install, active_count
import sys, json, io, csv
from types import SimpleNamespace
import numpy as np
import torch
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
sys.path.insert(0,str(ROOT/'pilot_01'))
from pilot_model import Collector, Replay, B_P
from cv12_replay import VehiclePID
from vehicle_v1.pilot_01.evaluate import smoke
install()
VAL=Path(json.loads((ROOT/'manifests/fixed.json').read_text())['map_dir'])
TRAIN=Path(json.loads((ROOT/'manifests/train.json').read_text())['map_dir'])
SEED=20261119
def stack(folder,ids,training=False):
    e=VehicleEnv(folder,len(ids),SEED,1,map_ids=ids,evaluation=not training,route='Global')
    col=Collector(e)
    # Skip random warm-up only for this disposable unit test to exercise both queues.
    col.tick=10000
    col.tick_tape[:,:,0]=10000
    cfg=SimpleNamespace(seed=1,horizon=3,buffer_size=8192,steps=8192,batch_size=256,multitask=False,drive_envs=16)
    rep=Replay(cfg,4096,90,'fixed_length',device='cpu')
    pid=VehiclePID(SimpleNamespace(constrain_p=True),{'b_P':B_P},[])
    return e,col,rep,pid

def act(state,t,log=None):
    e,col,rep,pid=state
    actions=np.zeros((e.size,e.cap,2),np.float32)
    out=e.step_all_agents(actions,np.ones(e.size,bool))
    col.observe_and_commit(e,actions,out,rep,log,10000+16*t)
    pid.refresh(rep.pending,t)
    pid.step()
    return out

def labels():
    with patch.dict(native.NATIVE_CONFIG['env'],num_maps=6):
        run=stack(ROOT/'build/fixtures',[2,3])
    e,c,r,pid=run
    data=act(run,1)
    f=r.save_state()['fields']
    assert f['obs'][[0,2],5].tolist()==[1.,0.]
    assert f['event'].tolist()==[0,0,0,1]
    assert f['cost'][[1,3]].tolist()==[0.,1.]
    assert f['r_goal'][[1,3]].tolist()==[.09375,0.]
    assert [q[2].item() for q in r.queue]==[0,90]
    assert list(pid.window)==[0.,1.]
    e.close()
    return dict(initial_incident=f['obs'][[0,2],5].tolist(),events=f['event'].tolist(),
                rewards=f['r_goal'][[1,3]].tolist(),task_labels=[q[2].item() for q in r.queue],
                cost_feedback=list(pid.window))

def equal(a,b):
    if isinstance(a,torch.Tensor):
        torch.testing.assert_close(a,b,rtol=0,atol=0,equal_nan=True)
    elif isinstance(a,np.ndarray): np.testing.assert_array_equal(a,b)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: equal(a[k],b[k])
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for v,w in zip(a,b):equal(v,w)
    else: assert a==b

def save_test():
    # M4 fixed real map, non-controlled id 646 enters at t=20.
    ids=[2538,8147,3712,7199]
    def follow(run):
        e,c,r,p=run
        rows=[]
        for t in range(20,91):
            out=act(run,t)
            d=e.dump()
            if t==20:
                x=d[d[:,1]==646][0]
                assert x[5] and not x[9:12].any() and out['returned'].sum()>0
            rows.append((d,e.actor_observations().copy(),out['next_obs_all'].copy(),out['rewards_ddr'].copy(),
                         out['native_reward'].copy(),out['events'].copy(),out['reached'].copy(),e.components.copy(),
                         e.track_ids.copy(),p.state_dict()))
        b,h=r.sample_with_history(1,10000+90*16)
        assert not torch.any(b['episode']!=b['episode'][:,:1])
        return rows,b.to_dict(),h,r.save_state(),p.state_dict(),e.meter.copy()
    with TemporaryDirectory(dir=ROOT/'build') as loc:
        file=Path(loc)/'resume.pt'
        run=stack(VAL,ids)
        e,c,r,p=run
        for t in range(1,20):act(run,t)
        x=e.dump()
        x=x[x[:,1]==646][0]
        assert x[16]==19 and not x[5] and not x[9:12].any()
        torch.save(dict(env=e.save(),collector=c.save(),replay=r.save_state(),pid=p.state_dict()),file)
        before=r.total_rows
        first=follow(run)
        e.close()
        saved=torch.load(file,weights_only=False,map_location='cpu')
        nxt=stack(VAL,ids)
        for obj,key in zip(nxt[:3],['env','collector','replay']):obj.restore(saved[key])
        nxt[3].load_state_dict(saved['pid'])
        second=follow(nxt)
        nxt[0].close()
        equal(first,second)
        assert first[-2]['readings']['vehicles']>0
        return dict(map_id=2538,track=646,save_at=19,reentry=20,until=90,replay_before=before,
                    replay_after=first[3]['total_rows'],pid_vehicles=first[-2]['readings']['vehicles'],
                    tol=0,next_batch=256,meters=first[-1])

def original(folder,mid):
    import struct
    with (Path(folder)/f'map_{mid:03d}.bin').open('rb') as f:
        _,_,n=struct.unpack('16sii',f.read(24));f.read(4*n)
        nobj,_=struct.unpack('ii',f.read(8))
        rows={}
        for _ in range(nobj):
            _,typ,track,n=struct.unpack('4i',f.read(16))
            xyz=np.fromfile(f,dtype='<f4',count=7*n).reshape(7,n)
            valid=np.fromfile(f,dtype='<i4',count=n)
            f.read(28)
            rows[track]=(typ,xyz,valid)
        return rows

def real():
    ids=[2538,8147,3712,7199,7579]
    ref=smoke(ids,str(VAL))
    outlog=io.StringIO()
    run=stack(VAL,ids)
    e,c,r,pid=run
    entries=list(csv.DictReader((ROOT/'manifests/fixed.csv').open()))
    orig=[original(VAL,m) for m in ids]
    pairs=frames=missing=rests=recovered=0
    eps=0.
    tags=[]
    for i,m in enumerate(ids):
        x=e.dump(i)
        n=int(e.active_counts[i]); tracks=[int(a['track_id']) for a in entries if int(a['map_id'])==m]
        assert n==active_count(str(VAL),m)==len(tracks)
        assert x[:n,1].tolist()==tracks and np.all(x[:n,2]==1) and (x[n:,3]==0).all()
        tags.extend((m,v) for v in tracks)
    for t in range(1,91):
        o=act(run,t,outlog)
        if t==90:break
        for i,m in enumerate(ids):
            rows=e.dump(i)
            n=int(e.active_counts[i])
            for x in rows[n:]:
                typ,xyz,valid=orig[i][int(x[1])]
                assert x[2]==typ and x[4] and x[5]==valid[t]
                if not valid[t]:
                    assert not x[9:12].any()
                    missing+=1
                elif not valid[t-1]:
                    assert not x[9:12].any()
                    recovered+=1
                else:
                    # Coordinates are centered in the simulator, velocities remain world-frame.
                    expected=(xyz[:3,t]-xyz[:3,t-1])/.1
                    diff=np.max(np.abs(x[9:12]-expected))
                    assert diff<.002,(m,x[1],t,x[9:12],expected)
                    eps=max(eps,diff)
                    frames+=1
                    rests+=int(not np.any(x[9:12]))
            for s,x in enumerate(rows[:n]):
                if x[23]!=-1:continue
                partner=e.obs_all[i,s,8:225].reshape(-1,7)
                used=0
                for j,y in enumerate(rows):
                    if j==s or y[23]!=-1 or not y[5] or np.sum((x[6:8]-y[6:8])**2)>2500: continue
                    proj=np.dot(y[9:11],[np.cos(y[12]),np.sin(y[12])])
                    speed=np.copysign(np.linalg.norm(y[9:11]),proj)
                    assert np.isclose(partner[used,6]*100,speed,atol=2e-5),(m,s,j,t,partner[used,6]*100,speed)
                    used+=1
                pairs+=used
    ep=[json.loads(x) for x in outlog.getvalue().splitlines()]
    assert len(ep)==len(tags)==len(ref['rows'])==r.num_eps==len(pid.window)
    row={(q['map_id'],q['track_id']):q for q in ref['rows']}
    f=r.save_state()['fields']
    for q,(start,count) in zip(ep,r.episodes):
        target=row[q['map_id'],q['track_id']]
        assert np.isclose(q['ddr_v4_return'],target['ddr_v4_return'],atol=2e-5)
        assert q['episode_cost']==target['episode_cost'] and q['success']==target['success']
        assert q['episode_length']==count-1 and f['obs'][start,5]==bool(target['reset_event'])
        assert np.isclose(float(f['r_goal'][start+count-1]),target['task_reward'],atol=2e-5)
        assert not f['event'][start] and torch.isnan(f['cost'][start])
        assert torch.equal((f['event'][start+1:start+count]!=0).float(),f['cost'][start+1:start+count])
    assert set(row)==set(tags)
    e.close()
    return dict(maps=ids,vehicles=len(ep),replay_transitions=r.total_rows-len(ep),partner_checks=pairs,
                continuous=frames,stopped=rests,gap=missing,returns=recovered,max_velocity_error=float(eps),
                metrics=ref['all_agents'],meter=e.meter)

def training():
    ids=list(range(16))
    run=stack(TRAIN,ids,training=True)
    e,c,r,p=run
    assert len(e.pool)==10000 and np.array_equal(e.pool,np.arange(10000))
    checks=0
    for t in range(1,92):
        o=act(run,t)
        assert e.actor_observations().shape==(16,32,1126)
        for i in np.flatnonzero(o['scene_reset']):
            assert o['replaced'][i] and e.ticks[i]==0
            x=e.dump(i)
            assert (x[:e.active_counts[i],2]==1).all() and not x[e.active_counts[i]:,9:12].any()
            checks+=1
    assert checks>=16 and not e.invalid_maps and r.num_eps==len(p.window)
    e.close()
    return dict(reopens=int(checks),motor_lives=r.num_eps,meters=e.meter)
if __name__=='__main__':
    for test in (labels,real,save_test,training):print(test.__name__,str(test())[:580])
