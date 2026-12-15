"""M6. Keep all paired vehicles and all forks for the same scene together."""
from pathlib import Path
import sys, json
import pandas as pd
import numpy as np
import torch

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from common_sp import atomic_write_json
from C_v9.intervention_stats import Cluster,cosine,norms,merge
OUT=ROOT/'analysis/m6'
STORE=ROOT/'artifacts/m6'
SPEC=json.loads((ROOT/'configs/m6.json').read_text())
MODES=list(SPEC['horizons'])
MAIN=['natural','natural_short_mid','natural_long','clean_frame','enriched']
RATES=['safe','collision','offroad','incident','timeout','nohit_timeout']
METRICS=['joint','process','task','ddr95',*RATES,'speed','completion']
PAIRS=[('H3','H0'),('H3','H3-stop'),('H5','H3'),('H1','H0'),('H3','H1'),
       ('H3-Task','H0'),('H3-Drive','H0'),('H3-Task','H3-Drive')]
R_PATH=ROOT.parent/'C_v9/R/evaluations/300000/default_actor_all_vehicles.csv'
M_KEYS=['scenario_id','track_id']


def load(path):
    return torch.load(path,map_location='cpu',weights_only=False)


def write(name,records):
    frame=pd.DataFrame(records)
    temp=OUT/(name+'.tmp')
    frame.to_csv(temp,index=False,float_format='%.12g')
    temp.replace(OUT/(name+'.csv'))
    return frame


def compare(cluster,scope,mask,left,right,leftname,rightname,boundary):
    d={key:left[key].astype(float)-right[key] for key in METRICS}
    # Ranges in points are formatted only at rendering time. Preserve raw rates here.
    stats=cluster.summarize(mask,d,list(d))
    return dict(scope=scope,left=leftname,right=rightname,comparison=boundary,**stats,
                delta_safe=float(d['safe'][mask].sum()),delta_incident=float(d['incident'][mask].sum()),
                extra_timeout=float(d['timeout'][mask].sum()),extra_nohit_timeout=float(d['nohit_timeout'][mask].sum()),
                rescued_incident=int((d['incident'][mask]==-1).sum()) if rightname!='Random' else None,
                added_incident=int((d['incident'][mask]==1).sum()) if rightname!='Random' else None)


def rankings(cluster,method,pred,keep,true,actions,grad):
    i,j=np.triu_indices(keep.shape[1],1)
    valid=keep[:,i]&keep[:,j]
    chosen=keep&(pred==np.where(keep,pred,-np.inf).max(1,keepdims=True))
    w=chosen/chosen.sum(1,keepdims=True)
    selected={k:(w*true[k]).sum(-1) for k in METRICS}
    prediction=pred[:,i]-pred[:,j]
    y=true['joint']
    dy=y[:,i]-y[:,j]
    different=valid&(np.abs(dy)>1e-10)
    hits=((different&(prediction*dy>0)).sum(1)+.5*(different&(prediction==0)).sum(1))
    n=different.sum(1)
    # First-order directional agreement is separate from ranking by the nonlinear score.
    first_order=np.einsum('nca,na->nc',actions-actions[:,:1],grad)
    slope=first_order[:,i]-first_order[:,j]
    directional_hits=((different&(slope*dy>0)).sum(1)+.5*(different&(slope==0)).sum(1))
    metrics=dict(accuracy=(hits,n),directional=(directional_hits,n),snapshot_accuracy=np.divide(hits,n,out=np.full_like(hits,np.nan),where=n>0),
                 regret=np.where(keep,y,-np.inf).max(1)-selected['joint'],tie_fraction=((valid&~different).sum(1),valid.sum(1)),
                 coverage=n>0,top1_return=selected['joint'],top1_safe=selected['safe'],top1_incident=selected['incident'],
                 top1_delta=selected['joint']-y[:,0],top1_delta_safe=selected['safe']-true['safe'][:,0],
                 mae=(np.where(keep,abs(pred-y),0.).sum(1)/keep.sum(1)))
    rows=[]
    for name in MAIN:
        mask=cluster.scopes[name]
        rows.append(dict(method=method,scope=name,n_pairs=int(n[mask].sum()),n_total_pairs=int(valid[mask].sum()),
                         n_different=int((n[mask]>0).sum()),**cluster.summarize(mask,metrics,list(metrics))))
    return rows,selected,hits,n,directional_hits


def forks():
    meta=pd.read_csv(ROOT.parent/'C_v9/analysis/interventions/snapshots.csv',dtype={'scenario_id':str})
    cl=Cluster(meta)
    chunks=[load(STORE/f'forks_{k:04d}.pt') for k in range(0,len(meta),SPEC['first_action']['batch'])]
    ids=np.concatenate([q['ids'] for q in chunks])
    assert np.array_equal(ids,meta.snapshot.values)
    arms=chunks[0]['arms']
    assert all(q['arms']==arms for q in chunks)
    arr={k:merge([q[k] for q in chunks]) for k in ('actions','keep','labels','gradients','pred','values')}
    actions,keep,y,g,pred,values=[arr[k] for k in arr]
    assert np.array_equal(values['H3'],values['H3-stop']) and np.array_equal(pred['H3'],pred['H3-stop'])
    actual={k:{v:y[v][:,i] for v in METRICS} for i,k in enumerate(arms)}
    actual['Random']={v:(actual['rand0'][v].astype(float)+actual['rand1'][v].astype(float))/2 for v in METRICS}
    b=actual['base']
    ok={k:norms(actions[:,arms.index(k)]-actions[:,0])>0 for k in arms}
    records,orientations,ranked,meta_timing,agreements=[],[],[],[],[]
    selected={}
    rankstats={}
    for name in MODES:
        up,down=name+'+',name+'-'
        pos,neg=ok[up],ok[down]
        ranks,selected[name],hits,n,dh=rankings(cl,name,pred[name],keep,y,actions,g[name])
        ranked.extend(ranks)
        rankstats[name]=(hits,n,dh)
        times=[d['times'][name] for d in chunks[1:] if len(d['ids'])==SPEC['first_action']['batch']]
        meta_timing.append(dict(method=name,steady_full_batches=len(times),
                                **{k+'_ms_per_frame':sum(t[k] for t in times)/sum(t['n'] for t in times)*1000 for k in ('forward','grad')}))
        for scope in MAIN:
            mask=cl.scopes[scope]
            change=actual[up]['joint']-b['joint']
            proxy=values[name].reshape(-1)-b['joint']
            cos=cosine(g[name],g['H0'])
            both=pos&neg
            comp=actual[up]['joint']-actual[down]['joint']
            orient=dict(feasible=pos,both=both,grad_norm=norms(g[name]),
                        cos0=cos,cos3=cosine(g[name],g['H3']),cos_stop=cosine(g[name],g['H3-stop']),
                        win_rate=(pos&(change>1e-10),pos),win_vs_reverse=(both&(comp>1e-10),both),
                        loss_rate=(pos&(change< -1e-10),pos),mae=abs(proxy),bias=proxy)
            orientations.append(dict(method=name,scope=scope,n_feasible=int((mask&pos).sum()),
                                     n_both=int((mask&both).sum()),**cl.summarize(mask,orient,list(orient))))
            for tag,target,m in [('all','base',mask),('matched_random','Random',mask&pos),('matched_reverse',down,mask&both)]:
                records.append(compare(cl,scope,m,actual[up],actual[target],name,target,tag))
    for left,right in PAIRS:
        u,v=left+'+',right+'+'
        hits,n,dh=rankstats[left]
        hits2,n2,dh2=rankstats[right]
        assert np.array_equal(n,n2)
        for scope in MAIN:
            mask=cl.scopes[scope]
            for tag,sub in [('all',mask),('matched',mask&ok[u]&ok[v])]:
                records.append(compare(cl,scope,sub,actual[u],actual[v],left,right,tag))
            records.append(compare(cl,scope,mask,selected[left],selected[right],left,right,'top1'))
            agreements.append(dict(left=left,right=right,scope=scope,**cl.summarize(mask,
                {'accuracy':(hits-hits2,n),'directional':(dh-dh2,n)},['accuracy','directional'])))
    for scope in MAIN:
        mask=cl.scopes[scope]
        for name in MODES:
            sub=mask&np.logical_and.reduce([ok[m+'+'] for m in MODES])
            records.append(compare(cl,scope,sub,actual[name+'+'],actual['Random'],name,'Random','all_seven_feasible'))
    write('fork_effects',records)
    write('ranking',ranked)
    write('ranking_deltas',agreements)
    write('directions',orientations)
    write('timing',meta_timing)
    starts=cl.scopes['natural']
    basehist=pd.read_csv(R_PATH,dtype={'scenario_id':str}).set_index(M_KEYS)
    ix=meta.loc[starts,M_KEYS].set_index(M_KEYS).index
    assert len(ix.unique())==len(basehist)==len(ix)
    compare_rows=basehist.loc[ix]
    assert np.allclose(compare_rows.start_goal_distance,meta.loc[starts,'start_goal_distance'])
    changed=compare_rows.safe_success.values!=b['safe'][starts]
    report=dict(forward_equal=True,n_snapshots=len(ids),unique_first_actions=int(keep.sum()),
                native_target_steps=int(y['steps'][keep].sum()),fork_seconds=float(sum(d['elapsed'] for d in chunks)),
                historical_safe=int(compare_rows.safe_success.sum()),current_safe=int(b['safe'][starts].sum()),
                historical_changed_safe=int(changed.sum()),historical_changes=compare_rows[changed].reset_index()[M_KEYS].to_dict('records'),
                control_joint_mae=float(np.mean(abs(b['joint'][starts]-(compare_rows.process_discounted+compare_rows.task_reward*compare_rows.task_return).values))))
    atomic_write_json(OUT/'forks.json',report)
    print('M6 branch results',report)


def actor():
    merged=[]
    stat,results=[],[]
    heads=json.loads((OUT/'actors.json').read_text())
    hist=pd.read_csv(R_PATH,dtype={'scenario_id':str}).set_index(M_KEYS)
    cl=Cluster(pd.read_csv(ROOT.parent/'C_v9/analysis/interventions/snapshots.csv',dtype={'scenario_id':str}))
    cl.codes=cl.ids.get_indexer(hist.index.get_level_values(0))
    assert (cl.codes>=0).all()
    masks={'all':np.ones(len(hist),bool),'long':hist.start_goal_distance.values>=100,
           'short_mid':hist.start_goal_distance.values<100,'target':hist.is_target.values,
           'outside_target':hist.is_target.values&~hist.starts_inside_goal_radius.values}
    outcomes={}
    for key in ['base',*heads['methods']]:
        df=hist if key=='base' else pd.DataFrame(load(STORE/f'actor_{key}.pt')['rows']).set_index(M_KEYS)
        assert df.index.is_unique and len(df)==len(hist)
        df=df.loc[hist.index]
        assert np.allclose(df.start_goal_distance,hist.start_goal_distance)
        task=df.task_reward*df.task_return
        assert np.allclose(task,1.5*np.clip((df.start_goal_distance-2)/8,0,1)*df.task_return,atol=2e-5)
        m=outcomes[key]=dict(joint=(df.process_discounted+task).values,process=df.process_discounted.values,task=task.values,
                              ddr95=df.ddr_v4_discounted.values,safe=df.safe_success.values,collision=df.collision.values,
                              offroad=df.offroad.values,incident=df.incident.values,timeout=df.timeout.values,
                              nohit_timeout=(df.timeout&~df.incident).values,speed=df.average_speed.values,completion=df.route_completion.values)
        merged.append(pd.DataFrame(m,index=hist.index).reset_index().assign(method=key))
        for scope,mask in masks.items():
            extra=heads['methods'].get(key,{})
            stat.append(dict(method=key,scope=scope,n_safe=int(m['safe'][mask].sum()),**cl.summarize(mask,m,list(m)),
                             **{k:v for k,v in extra.items() if k!='cos'},cos_h0=extra.get('cos',{}).get('H0'),
                             cos_h3=extra.get('cos',{}).get('H3'),cos_stop=extra.get('cos',{}).get('H3-stop')))
    outcomes['Random']={v:(outcomes['Random0'][v].astype(float)+outcomes['Random1'][v].astype(float))/2 for v in METRICS}
    for scope,mask in masks.items():
        for k,r in [*PAIRS,*[(k,r) for k in MODES for r in ('base','Random')]]:
            results.append(compare(cl,scope,mask,outcomes[k],outcomes[r],k,r,'params'))
    write('actor_effects',results)
    write('actor_summary',stat)
    write('actor_vehicle',pd.concat(merged))
    print('M6 parameter results',[(r['method'],r['n_safe']) for r in stat if r['scope']=='all'])


if __name__=='__main__':
    if '--forks' not in sys.argv:
        actor()
    if '--actor' not in sys.argv:
        forks()
