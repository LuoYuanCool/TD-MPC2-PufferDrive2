"""Read complete immutable records. All event times below are zero-based action indices."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
EARLY = (5000, 10000, 50000)
GROUPS = ('D1','B1','R1','D2','B2','D3','B3','A1','R2','R3')
COUNTS = dict(fixed=1802, independent=1691, fresh=1843)
SEED = 1213


def folder(group, step, cohort='fixed'):
    return (ROOT/group/'evaluations' if cohort=='fixed' else ROOT/cohort/group)/str(step)


def ready(group, step, cohort='fixed'):
    d = folder(group, step, cohort)
    p = d/'default_actor.json'
    if not p.is_file() or any(not (d/f'default_actor_{file}.csv').is_file()
                              for file in ['targets','all_vehicles']):
        return False
    record = json.loads(p.read_text())
    assert tuple(record[k] for k in ('experiment','group','step','checkpoint_updates','training_seed','cohort')) == (
        'C_v12', group, step, step, int(group[1]), cohort)
    if step in (*EARLY, 100000, 200000, 300000) and group[0]!='R':
        return 'readout' in record and (d/'readout_frames.npz').is_file()
    if step in EARLY and group[0]=='R':
        return 'reference' in record and (d/'reference.npz').is_file()
    return True


def cars(group, step, cohort='fixed'):
    assert ready(group, step, cohort)
    df = pd.read_csv(folder(group,step,cohort)/'default_actor_all_vehicles.csv',
                     dtype={'scenario_id':str})
    assert len(df)==COUNTS[cohort] and df.scenario_id.nunique()==256
    return df.set_index(['scenario_id','track_id'],verify_integrity=True)


def complete_indices(tick, event, reached, limit, ids):
    """At risk through and including first incident. No labels past it."""
    start = np.flatnonzero(tick==0)
    assert start[0]==0
    vehicle = np.cumsum(tick==0)-1
    n = np.diff(np.r_[start,len(tick)])
    assert np.array_equal(tick, np.arange(len(tick))-start[vehicle])
    assert np.array_equal(reached|limit, np.r_[tick[1:]==0,True])
    assert all(np.array_equal(v,v[start[vehicle]]) for v in ids)
    assert np.isin(event,[0,1,2]).all() and np.all(n<=90)
    first = np.minimum.reduceat(np.where(event!=0, tick, 999),start)
    typ = event[start+np.minimum(first, n-1)]
    assert np.array_equal(typ!=0,first<999)
    return vehicle, start, first, typ, tick<=first[vehicle]


def replay_sample(saved):
    r = saved['replay']
    f = {k:v.numpy() for k,v in r['fields'].items()}
    cap = r['capacity']
    spans = np.asarray(r['spans'], dtype=np.int64)
    spans = spans[spans[:,0] >= r['total_rows']-cap]
    assert np.all(spans[:,0]+spans[:,1] <= r['total_rows']) and spans[:,1].min()>=2
    total = len(spans)
    all_maps = len(np.unique(f['map_id'][spans[:,0]%cap]))
    pick = np.sort(np.random.default_rng(SEED).choice(total, min(total,2048), replace=False))
    spans = spans[pick]
    n = spans[:,1]-1
    tick = np.arange(n.sum())-np.repeat(n.cumsum()-n, n)
    ix = (np.repeat(spans[:,0],n)+tick)%cap
    nxt = (ix+1)%cap
    assert np.array_equal(f['episode'][ix],f['episode'][nxt])
    assert np.all(f['collection_world_step'][nxt]-f['collection_world_step'][ix]==16)
    assert np.isfinite(f['terminated'][nxt]).all() and np.isnan(f['terminated'][ix[tick==0]]).all()
    event,goal,limit = f['native_event'][nxt],f['terminated'][nxt].astype(bool),f['time_limit'][nxt]
    v,starts,first,typ,keep = complete_indices(tick,event,goal,limit,[f['map_id'][ix], f['episode'][ix]])
    assert len(np.unique(f['episode'][ix[starts]]))==len(spans)
    assert np.allclose(f['task_clock'][ix,0],1-tick/90.,atol=1e-6)
    assert np.array_equal(keep,f['clean'][ix].astype(bool))
    sel = ix[keep]
    # Read physical rows in storage order. Never materialize the full 1M-row buffer.
    obs = np.empty((len(sel),1126), np.float32)
    order = np.argsort(sel)
    for b in range(0,len(order),4096):
        j = order[b:b+4096]
        obs[j] = np.concatenate([f[k][sel[j]] for k in ('obs','condition','task_clock')],-1)
    a = nxt[keep]
    d = dict(obs=obs, action=f['action'][a], event=event[keep], goal=goal[keep],
             drive=f['reward'][a]-f['r_goal'][a], v=v[keep], tick=tick[keep],
             cluster=f['map_id'][sel], initial=f['initial_goal_distance'][sel],
             first=first[v[keep]], typ=typ[v[keep]])
    ids = pd.DataFrame(dict(episode=f['episode'][ix[starts]],absolute_start=spans[:,0],
                           map_id=f['map_id'][ix[starts]],actions=n,first=np.where(first<999,first,-1)))
    return d, spans, ids, dict(pool_vehicles=total,pool_maps=all_maps,selected_actions=len(ix),
                               overwritten_spans=len(r['spans'])-total)


def common_sample():
    """Frozen V9-D inputs, logged actions and *behavior* outcomes. Never deploy labels."""
    base = ROOT.parent/'C_v9'
    meta = json.loads((base/'D/evaluations/300000/default_actor.json').read_text())
    path = base/meta['first_life']
    with np.load(path,allow_pickle=False) as x:
        tick,ev,goal,lim,sc,tr = (x[k] for k in ['tick','event','reached','true_time_limit','scenario_id','track_id'])
        v,starts,first,typ,valid = complete_indices(tick,ev,goal,lim,[sc,tr])
        assert len(starts)==1802 and np.array_equal(valid,x['clean_before'])
        o = x['obs']
        assert o.shape==(len(tick),1126) and np.allclose(o[:,-2],1-tick/90.)
        assert np.all(o[starts,-5:-2]==1.)
        keys = pd.MultiIndex.from_arrays([sc[starts],tr[starts]],names=['scenario_id','track_id'])
        assert keys.is_unique
        initial = x['start_goal_distance']
        shared = dict(obs=o[starts], keys=keys, initial=initial[starts],cluster=sc[starts])
        pick = np.sort(np.random.default_rng(SEED).choice(len(starts),256,replace=False))
        k = np.isin(v,pick)&valid
        pool = dict(obs=o[k], action=x['action'][k], event=ev[k], goal=goal[k],
                    drive=np.full(k.sum(),np.nan),v=v[k], tick=tick[k], cluster=sc[k],
                    initial=initial[k], first=first[v[k]],typ=typ[v[k]])
        df = keys[pick].to_frame(index=False)
        df['actions'] = np.diff(np.r_[starts,len(tick)])[pick]
        df.to_csv(OUT/'common_ids.csv',index=False)
        return shared,pool


def first_frames(shared,group,step):
    """Use V12 vehicle outcomes only. Return recorded actions when available."""
    table = cars(group,step).loc[shared['keys']]
    assert np.allclose(table.start_goal_distance, shared['initial'],atol=1e-5,rtol=0)
    # Initial speed in the fleet CSV is a magnitude.
    assert np.allclose(table.v0, np.abs(shared["obs"][:,2])*100, atol=1e-4)
    assert (table[['w_progress','w_comfort','w_risk']].values==1.).all()
    n = len(table)
    first = table.first_incident_tick.to_numpy()
    typ = table.first_incident_collision.to_numpy()+2*table.first_incident_offroad.to_numpy()
    assert np.array_equal(first>=0,typ!=0)
    first = np.where(first>=0,first,999)
    data = dict(obs=shared['obs'],v=np.arange(n),tick=np.zeros(n,int),first=first,typ=typ,
                cluster=shared['cluster'],initial=shared['initial'],event=np.where(first==0,typ,0),
                goal=(table.episode_length.eq(1)&table.success).to_numpy(),drive=np.full(n,np.nan))
    if group[0]!='R':
        with np.load(folder(group,step)/'readout_frames.npz') as x:
            k = x['tick']==0
            keys = pd.MultiIndex.from_arrays([x['scenario_id'][k],x['track_id'][k]])
            order = keys.get_indexer(shared['keys'])
            assert len(keys)==n and order.min()>=0
            for key in ('action','drive_true','joint_probs','drive_pred'):
                data['drive' if key=='drive_true' else key]=x[key][k][order]
            assert np.array_equal(x['event'][k][order],data['event'])
            assert np.array_equal(x['reached'][k][order],data['goal'])
    return data


def reference(shared,group,step):
    """Union of real R observations. Only form a history where all intervening frames exist."""
    table = cars(group,step).loc[shared['keys']]
    with np.load(folder(group,step)/'reference.npz') as x:
        anchor,offset = np.nonzero(x['valid'])
        k = x['valid']
        keys = pd.MultiIndex.from_arrays([x['scenario_id'],x['track_id']])
        veh = shared['keys'].get_indexer(keys)[anchor]
        assert veh.min()>=0 and int(x['step'])==step and int(x['seed'])==int(group[1])
        t = x['tick'][anchor]+offset
        key = veh*100+t
        _,j,inv = np.unique(key,return_index=True,return_inverse=True)
        inv = inv.reshape(-1)
        obs = x['obs'][k]
        assert np.array_equal(obs,obs[j][inv]) and np.allclose(obs[:,-2],1-t/90.)
        assert np.array_equal(obs[t==0],shared['obs'][veh[t==0]])
        first = table.first_incident_tick.to_numpy()[veh]
        typ = (table.first_incident_collision+2*table.first_incident_offroad).to_numpy()[veh]
        first = np.where(first<0,999,first)
        assert np.array_equal(x['clean_before'][k],t<=first)
        assert np.array_equal((x['reached']|x['true_time_limit'])[k],t+1==table.episode_length.to_numpy()[veh])
        j = j[t[j]<=first[j]]
        assert np.array_equal(x['event'][k][j],np.where(t[j]==first[j],typ[j],0))
        return dict(obs=obs[j],v=veh[j],tick=t[j],first=first[j],typ=typ[j],action=x['action'][k][j],
                    drive=x['drive_true'][k][j],goal=x['reached'][k][j],event=x['event'][k][j],
                    cluster=shared['cluster'][veh[j]],initial=shared['initial'][veh[j]])
