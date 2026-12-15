"""M4. Mix exactly one focal car per native scene, preserving the official batch and lane seeds."""
import json
from time import monotonic
import numpy as np
import pandas as pd
import torch

from evaluate import ROOT, setup, load_agent, VAL_MAP_IDS_PATH, EVAL_SEED, atomic_write_json
from driving_stats import read, hist, save, draws, interval, draws_for
from C_v6.evaluate import BASE_FIELDS, FRAME_FIELDS, LEGACY_PLACEHOLDERS, capture_frame, first_life, enrich_life
from C_v7.ranking import fleet

DEST=ROOT/'analysis/crossplay'
CELLS=['250_250','250_300','300_250','300_300']
STRATA=['指定车','长途','指定长途','非指定长途']


def mixed(focal,background,cfg,maps,reference):
    from cv6_model import policy_actions
    rows=[]
    for offset in range(0,len(maps),cfg.drive_envs):
        group=maps[offset:offset+cfg.drive_envs]
        selected=[]
        for map_id in group:
            df=reference[reference.map_id==map_id].sort_values(['is_target','agent_slot'],ascending=[False,True])
            selected.append(list(df.agent_slot))
        for rank in range(max(map(len,selected))):
            env=fleet(cfg,group)
            try:
                active=env.active_mask.astype(bool)
                live=active.copy()
                focus=np.zeros_like(active)
                identities={}
                for i,slots in enumerate(selected):
                    if rank>=len(slots):
                        continue
                    s=slots[rank]
                    ident=env.slot_identity(i,s)
                    if (ident['scenario_id'],ident['track_id']) not in reference.index or not active[i,s]:
                        raise ValueError('Wrong native focal slot')
                    focus[i,s]=True
                    identities[i,s]=ident
                inds=np.nonzero(focus)
                dt=float(env.cfg['dt'])
                initial=env.conditions.copy()
                assert np.all(initial[active]==1.) and (focus.sum(1)<=1).all()
                cells=np.empty((env.max_steps,len(identities),len(BASE_FIELDS)),np.float32)
                detail=np.empty((env.max_steps,len(identities),len(FRAME_FIELDS)),np.float32)
                lengths=np.zeros(len(identities),np.int32)
                for tick in range(env.max_steps):
                    if not live[inds].any():
                        break
                    lanes=live.any(1)
                    acted=active&lanes[:,None]
                    packed=env.actor_observations()[acted]
                    torch.manual_seed(EVAL_SEED+offset*1000+tick)
                    planned=policy_actions(background,packed,deterministic=True)
                    alternate=policy_actions(focal,packed,deterministic=True)
                    replace=focus[acted]
                    planned[replace]=alternate[replace]
                    actions=np.zeros((*active.shape,2),np.float32)
                    actions[acted]=planned
                    if not np.isfinite(actions).all():
                        raise FloatingPointError('Invalid cross-policy action')
                    o=env.step_all_agents(actions,lanes)
                    step,trace=capture_frame(o,env,actions,'Global')
                    cells[tick],detail[tick]=step[inds],trace[inds]
                    lengths+=live[inds]
                    live &= ~(o['terminated']|o['truncated'])
                if live[inds].any():
                    raise ValueError('Unclosed first life')
                for j,((i,s),ident) in enumerate(identities.items()):
                    n=lengths[j]
                    row=first_life(ident,initial[i,s],cells[:n,j].astype(np.float64),dt)
                    enrich_life(row,detail[:n,j],'Global',dt)
                    for k in LEGACY_PLACEHOLDERS:
                        del row[k]
                    row.update(incident=row['collision'] or row['offroad'],incident_seconds=dt*row['episode_cost'],
                               task_return=.99**int(n-1) if row['safe_success'] else 0.)
                    rows.append(row)
            finally:
                env.close()
        print('mixed',offset+len(group),'scenes',len(rows),'focal vehicles',flush=True)
    d=pd.DataFrame(rows).set_index(hist.KEY,verify_integrity=True).sort_index()
    hist.paired_inputs(reference,d,background=True)
    np.testing.assert_allclose(reference[['v0','w_progress','w_comfort','w_risk']],d[['v0','w_progress','w_comfort','w_risk']],rtol=0.,atol=1e-5)
    return d


def pairs(populations):
    point=[]
    effects=[]
    for j,stratum in enumerate(STRATA):
        sub={}
        for key,d in populations.items():
            long=d.start_goal_distance>=100
            s=d[[d.is_target,long,long&d.is_target,long&~d.is_target][j]]
            if not sub:
                ids,weights=draws_for(s)
                info=dict(stratum=stratum,n=len(s),scenes=len(ids))
            v=draws(s,ids,weights)
            sub[key]=v
            r=hist.stats(s)
            r.update(incident_rate=s.incident.mean(),n_incident=int(s.incident.sum()),incident_seconds=s.incident_seconds.mean())
            q=np.quantile(v[1:,0],[.025,.975])
            point.append(dict(stratum=stratum,cell=key,**r,safe_low=q[0]/100,safe_high=q[1]/100))
        a,b,c,d=[sub[k] for k in CELLS]
        for name,x in [('focus_old_bg',c-a),('focus_new_bg',d-b),('bg_old_focus',b-a),('bg_new_focus',d-c),
                       ('focus_main',((c-a)+(d-b))*.5),('bg_main',((b-a)+(d-c))*.5),
                       ('interaction',(d-b)-(c-a)),('joint',d-a)]:
            effects.append(dict(**info,effect=name,**interval(x,info['n'])))
    return pd.DataFrame(point),pd.DataFrame(effects)


def run():
    started=monotonic()
    DEST.mkdir(parents=True,exist_ok=True)
    old=read('shared',250000)
    new=read('R',300000)
    hist.paired_inputs(old,new,background=True)
    keep=old.is_target|old.start_goal_distance.ge(100)
    ref=old[keep]
    pop={'250_250':ref,'300_300':new[keep]}
    files={k:DEST/(k+'.csv') for k in CELLS}
    maps=json.loads(VAL_MAP_IDS_PATH.read_text())
    begin=monotonic()
    if any(not files[k].exists() for k in CELLS[1:3]):
        setup('C_v10/M4')
        old_ag,cfg=load_agent('shared',250000)
        new_ag,_=load_agent('R',300000)
        for key,f,b in [('250_300',old_ag,new_ag),('300_250',new_ag,old_ag)]:
            if not files[key].exists():
                start=monotonic()
                result=mixed(f,b,cfg,maps,ref)
                save(result.reset_index(),files[key])
                atomic_write_json(DEST/(key+'.json'),dict(seconds=monotonic()-start,seed=EVAL_SEED,
                    n=len(result),first_life_transitions=int(result.episode_length.sum())))
        del old_ag,new_ag
    for key in CELLS[1:3]:
        p=pd.read_csv(files[key],dtype={'scenario_id':str}).set_index(hist.KEY,verify_integrity=True).sort_index()
        hist.paired_inputs(ref,p,background=True)
        pop[key]=p
    for key in [CELLS[0],CELLS[-1]]:
        save(pop[key].reset_index(),files[key])
    point,effects=pairs(pop)
    save(point,DEST/'cells.csv')
    save(effects,DEST/'effects.csv')
    atomic_write_json(DEST/'timing.json',dict(n=len(ref),scenes=ref.index.get_level_values(0).nunique(),
        reused='shared@250K and R@300K',wall_s=monotonic()-started,
        mixed_s=sum(json.loads((DEST/(k+'.json')).read_text())['seconds'] for k in CELLS[1:3])))
    print(point[['stratum','cell','n','n_safe_success','n_incident','n_dnf']].to_string(index=False))


if __name__=='__main__':
    run()
