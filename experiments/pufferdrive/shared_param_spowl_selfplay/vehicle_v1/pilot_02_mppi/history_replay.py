"""pilot_01 replay metadata reconstruction, CPU, no env steps or network updates."""
import json
import os
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / 'pilot_01'
OUT = ROOT/'history'
GROUPS = ('B','D','Dplus')
SETS = ('fixed','independent','fresh')
OUT.mkdir(exist_ok=True)


def lines(group, name):
    with (OLD/group/'logs'/f'{name}.jsonl').open() as f:
        yield from map(json.loads, f)


def resume(group, step):
    cp = torch.load(OLD/group/'checkpoints'/f'resume-{step:08}.pt', mmap=True, map_location='cpu', weights_only=False)
    assert cp['gradient_updates']==step==cp['readout']['updates'] and cp['group']==group
    return cp['replay']


def paths(g, c='fixed', n=300000):
    return ((OLD/g/'evaluations') if c=='fixed' else (OLD/c/g))/str(n)


def on_disk_fields(g):
    """Two read-only ring snapshots cover all committed transitions, incl. start sentinels."""
    p, q = resume(g,200000), resume(g,300000)
    split = int(p['total_rows'])
    end = int(q['total_rows'])
    cap = p['capacity']
    assert end - cap <= split <= cap == 1000000 == q['capacity']
    assert p['recent_rows']==q['recent_rows']==200000
    ix = np.arange(split,end) % cap
    keys='episode collection_world_step native_event action terminated time_limit truncated initial_goal_distance clean map_id'.split()
    a = {k:np.concatenate((p['fields'][k].numpy(), q['fields'][k].numpy()[ix])) for k in keys}
    logs = [(v['replay_episode'],v['episode_length'],v['world_steps'],v['map_id'],v['track_id'],
             v['collision_steps'],v['offroad_steps']) for j in ('common',g) for v in lines(j,'episodes')]
    uid, length, world, maps, track, col, off = np.array(logs).T
    np.testing.assert_array_equal(uid,np.arange(len(logs)))
    starts = np.cumsum(length+1) - length - 1
    ends = starts+length+1
    np.testing.assert_array_equal(a['episode'], np.repeat(uid,length+1))
    np.testing.assert_array_equal(a['map_id'],maps[a['episode']])
    np.testing.assert_array_equal(a['collection_world_step'][ends-1],world)
    np.testing.assert_array_equal(np.add.reduceat((a['native_event']==1).astype(int),starts),col)
    np.testing.assert_array_equal(np.add.reduceat((a['native_event']==2).astype(int),starts),off)
    last = np.zeros(end,dtype=bool)
    last[ends-1]=True
    np.testing.assert_array_equal(last,(a['terminated']==1)|a['truncated']|a['time_limit'])
    assert (np.diff(a['collection_world_step'])[~last[:-1]]==16).all()
    first = np.zeros(end,dtype=bool)
    first[starts]=True
    assert np.isnan(a['action'][first]).all() and np.isfinite(a['action'][~first]).all()
    return NS(**a, starts=starts, ends=ends, world=world, length=length, first=first,
              long=a['initial_goal_distance']>=100, any_incident=(col+off)[a['episode']]>0,
              last=last, tick=np.arange(end)-starts[a['episode']], cap=cap, track=track,
              rng2=p['rng'], rng3=q['rng'], cp=q)


def depth_masks(s, floor, a, k):
    # Independent reconstruction from logical timestamps and old logs.
    t = s[None,:]+np.arange(3)[:,None]
    prev = np.minimum(a.tick[t],t-floor)
    assert (a.episode[t]==a.episode[t+1]).all() and not a.last[t].any()
    h1, h2 = prev>=1,prev>=2
    for depth,ok in [(1,h1),(2,h2)]:
        old = (t-depth)[ok]
        assert np.array_equal(a.episode[old],a.episode[t[ok]])
        assert (a.collection_world_step[t[ok]]-a.collection_world_step[old]==depth*16).all()
        assert not a.last[old].any()
    return dict(step=k,n=t.size, h1=h1.sum(),h2=h2.sum(),h1_outside=h1[0].sum(),h2_outside=h2[:2].sum(),
                no_h1_life_start=(a.tick[t]==0).sum(),no_h2_life_start=(a.tick[t]<2).sum(),
                no_h1_evicted=((a.tick[t]>=1)&~h1).sum(),no_h2_evicted=((a.tick[t]>=2)&~h2).sum(),
                terminal=a.last[t+1].sum(),incident=(a.native_event[t+1]>0).sum(),
                w0=(1-.5*h1).sum(),w1=(.5*h1-.25*h2).sum(),w2=(.25*h2).sum(),
                same_life=True,physical_wrap=(((t+1)%a.cap)<(t%a.cap)).sum())


def verify_live_code(a, chosen):
    """Run the installed history sampler and packed-label preparation on CPU only.

    A lightweight tag encodes observations in aligned_targets. No learned
    network is required to test indexing, masking or label alignment.
    """
    from local02 import activate
    activate()
    from pilot_model import Replay
    from vehicle_v1.pilot_01.readout import aligned_targets
    from tensordict import TensorDict
    cfg=NS(seed=1,horizon=3,buffer_size=a.cap,steps=a.cap,batch_size=256,multitask=False,drive_envs=16)
    rep=Replay(cfg,200000,90,'fixed_length',device='cpu')
    rep._storage_device=torch.device('cpu')
    ring=TensorDict(a.cp['fields'],batch_size=[a.cap])
    rep._buffer=NS(_storage=NS(_storage=ring,get=lambda ix:ring[ix]))
    rep.total_rows=len(a.episode)
    floor=rep.total_rows-a.cap
    rep.first_recent,rep.first_global,rep.n_eligible_ever=1,0,2
    orig=chosen.copy()
    # Deliberate edge starts: physical ring wrap, expired predecessor, start of new life.
    valid=np.flatnonzero((a.starts>=floor+4)&(a.length>=4))
    specials=[floor,floor+1,a.cap-2,a.cap-1,a.cap,a.cap+1,a.starts[valid[0]],a.starts[valid[-1]]]
    assert all(a.episode[i]==a.episode[i+3] for i in specials)
    class Tagged:
        @staticmethod
        def encode(x, task):
            return x[...,-2:-1]
        @staticmethod
        def next(z,u,task):
            return z*2 + u[...,:1]
    results=[]
    for edge in (False,True):
        chosen = orig.copy()
        if edge: chosen[:len(specials)]=specials
        # Supply only window starts. All replay reads, masks, packaging and
        # target construction below are performed by the original implementation.
        def select(first,lower,shape):
            s=chosen[128:] if first else chosen[:128]
            assert s.min()>=lower
            rep._tapped.append(s.reshape(shape))
            return rep._tapped[-1]
        rep._sample_starts=select
        td,h=rep.sample_with_history(1,310000)
        obs,u,r,pack,_=rep._prepare_batch(td[0])
        hist=tuple(v[0] for v in h)
        p_obs,p_act,p_ok,con=hist
        state=chosen[None,:]+np.arange(3)[:,None]
        for depth in (1,2):
            prev_ok=(a.tick[chosen]>=depth)&(chosen-depth>=floor)
            assert (p_ok[-depth].numpy()==prev_ok).all()
            assert not p_act[-depth,~prev_ok].any() and not p_obs[-depth,~prev_ok].any()
            torch.testing.assert_close(p_act[-depth,prev_ok],torch.from_numpy(a.action[chosen[prev_ok]-depth+1]))
            p=(chosen[prev_ok]-depth)%a.cap
            assert torch.equal(p_obs[-depth,prev_ok],torch.cat([ring[k][p] for k in ('obs','condition','task_clock')],-1))
        assert con.all() and torch.isfinite(p_act).all()
        assert np.array_equal(pack[...,7],a.native_event[state+1]) and np.array_equal(u,a.action[state+1])
        assert np.array_equal(pack[...,0],a.terminated[state+1])
        features,rew,label,valid,weights=aligned_targets(Tagged(),obs[...,-2:-1],u,pack,r,hist)
        assert valid.all() and torch.equal(weights.sum(0),valid.float())
        np.testing.assert_array_equal(label,(a.native_event[state+1]!=0)*2+(a.terminated[state+1]==1))
        np.testing.assert_array_equal(rew,r[...,0]-pack[...,4])
        for depth in range(3):
            keep=(a.tick[state]>=depth)&(state-depth>=floor)
            np.testing.assert_array_equal(weights[depth]>0,keep)
            assert np.array_equal(features[depth,...,1:][keep],a.action[state[keep]+1])
            test=ring['task_clock'][(state[keep]-depth)%a.cap,0]
            for d in reversed(range(depth)):
                test=2*test+torch.as_tensor(a.action[state[keep]-d,0])
            assert torch.allclose(features[depth,...,0][keep],test,rtol=0.,atol=0.)
        broken = con.clone()
        broken[1,0] = False
        padded = aligned_targets(Tagged(),obs[...,-2:-1],u,pack,r,(*hist[:3],broken))
        assert not padded[-2][1:,0].any() and not padded[-1][:,1:,0].any()
        results.append(dict(batch='edge' if edge else 'actual_300k',n=chosen.size,valid=int(valid.sum()),
                            h1=int((weights[1]>0).sum()),h2=int((weights[2]>0).sum()),
                            sentinels_zero=True,labels_match=True,history_match=True,padding_masked=True))
    return dict(floor=floor,earliest_life_first_row=int(a.starts[a.episode[floor]]),
                newest_row=rep.total_rows-1,wrap_pre_life=int(a.episode[a.cap-1]),
                wrap_post_life=int(a.episode[a.cap]),tests=results)


def reconstruct(g,parent):
    a=on_disk_fields(g)
    records={x['gradient_updates']:x for x in lines(g,'training')}
    samples={x['step']:x for x in lines(g,'samples')}
    elig=a.length>=3
    left,right=a.starts[elig],a.ends[elig]
    rng=np.random.default_rng()
    rng.bit_generator.state=parent['rng']
    overlap=parent['recent_global_overlap']
    n=0
    totals=np.zeros((2,8),dtype=np.int64)
    windowstats=[]
    depthstats=[]
    # Precompute whether each 3-action window contains any incident.
    has_event=(a.native_event!=0)
    hit=np.zeros_like(has_event)
    hit[:-3]=has_event[1:-2]|has_event[2:-1]|has_event[3:]
    action_sat=np.abs(a.action)>.95
    post=~a.clean
    lookups=[a.long,a.any_incident,post,hit,action_sat[:,0],action_sat[:,1]]
    for k in range(100016,300001,16):
        m=a.world.searchsorted(k+10000,side='right')
        count=a.ends[m-1]
        ng=right.searchsorted(count,side='right')
        floor,near=max(0,count-a.cap),max(0,count-200000)
        both=[]
        for i,lower in enumerate((floor,near)):
            slot=rng.integers(right.searchsorted(lower+4),ng,size=(16,128))
            start=np.maximum(left[slot],lower)
            s=start+rng.integers(0,right[slot]-start-3)
            both.append(s)
            recent=(s>=near).sum()
            overlap+=int(recent)*(i==0)
            totals[i,0]+=s.size
            totals[i,1]+=recent
            for j,field in enumerate(lookups):
                totals[i,j+2]+=field[s+(j>=4)].sum()
        if k%2000 and k!=100016: continue
        data=np.concatenate(both,axis=-1)
        idx=100001 if k==100016 else k
        last=data[0] if k==100016 else data[-1]
        if idx in samples:
            x=samples[idx]
            np.testing.assert_array_equal(a.episode[last],x['ids'])
            np.testing.assert_array_equal(a.collection_world_step[last],x['times'])
            assert count==x['rows']
            n+=1
        if k==100016: continue
        assert count==records[k]['replay_total_rows'] and overlap==records[k]['replay_age']['global_sampled_in_recent']
        assert records[k]['replay_age']['recent_fallback_windows']==0
        if g=='Dplus':
            d=depth_masks(last,floor,a,k)
            for key,log in [('n','rd_valid'),('h1','rd_depth1_count'),('h2','rd_depth2_count')]:
                assert d[key]==records[k]['metrics'][log],(k,key,d[key],records[k]['metrics'][log])
            depthstats.append(d)
        if k in (200000,300000):
            assert rng.bit_generator.state==(a.rng2 if k==200000 else a.rng3)
        if k%10000==0:
            frame=(a.collection_world_step>k)&(a.collection_world_step<=k+10000)&~a.first
            # Complete logged trajectories only; ongoing lives at the 300K end have no committed rows.
            row=dict(group=g,step=k,completed_train_frames=int(frame.sum()),sat_long=action_sat[frame,0].mean(),sat_steer=action_sat[frame,1].mean())
            for label,t in zip(('global','recent'),totals):
                assert t[0]==128*10000
                for name,v in zip(('within_recent','long','incident_life','post_incident','window_incident','sat_long_start','sat_steer_start'),t[1:]):
                    row[label+'_'+name]=v/t[0]
            windowstats.append(row)
            totals.fill(0)
    assert n==len(samples)
    if g=='Dplus':
        pd.DataFrame(depthstats).to_csv(OUT/'depth_samples.csv',index=False)
        tests=verify_live_code(a,last)
        (OUT/'depth_edges.json').write_text(json.dumps(tests,indent=2)+'\n')
        print(tests)
    print(g,len(windowstats),n,'samples OK, RNG at 200/300K OK')
    return windowstats

if __name__=='__main__':
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    torch.set_num_threads(1)
    parent=resume('common',100000)
    rows = []
    for g in ('Dplus','D','B'):
        rows.extend(reconstruct(g,parent))
    pd.DataFrame(rows).to_csv(OUT/'replay.csv',index=False)
