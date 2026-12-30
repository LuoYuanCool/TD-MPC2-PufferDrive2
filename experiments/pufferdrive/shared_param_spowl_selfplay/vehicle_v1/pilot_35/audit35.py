"""Independent CPU aggregation of completed periods. The trainer never imports this module."""
from score35 import *
from clock35 import RUNTIME,SOURCES
from collections import Counter
def items(name):
    p=J/'logs'/f'{name}.jsonl'
    if not p.exists():return
    with p.open() as f:
        for s in f:
            if s.endswith('\n'):yield json.loads(s)
def tally():
    logs=list(items('summary'))
    if not logs:return
    stop=logs[-1]['k']
    first=[];bundles=[];effect=[]
    for j,v in enumerate(logs,1):
        k=v['k'];assert j*1000==k
        q=v['period'];ind=v['independent'];b=v['packet']
        assert b['k']==k-1000 and sum(b['ledger'].values())<=600
        assert all(q[name]==1000 for name in RUNTIME)
        assert ind['max_map']<=128
        probe=json.loads((J/f'proof/probe_{k-999}.json').read_text())
        assert probe['step']==k-999
        first.append(probe)
        item=dict(k=k,**{n:z for n,z in b.items() if n!='k' and not isinstance(z,(list,dict))},
            **{f'budget_{n}':z for n,z in b['ledger'].items()},budget=sum(b['ledger'].values()),max_map=ind['max_map'],**q)
        for n in ('new','old','response','wm'):
            item.update({n+'_'+key:z for key,z in ind[n].items()})
        bundles.append(item)
        for name in SOURCES:
            g,f=name.split('_')
            src='F_rows' if f=='wm' else f+'_maps'
            effect.append(dict(k=k,name=name,attempts=1000,with_data=q.get(src+'_nz',0),records=ind[f]['count'],
                distinct=ind[f]['distinct'],maps=ind[f]['maps'],max_uses=ind[f]['maximum'],
                grad=q.get(name+'_grad_nz',0),merged=q.get(name+'_add_nz',0),clipped=q.get(name+'_clipped_nz',0),
                share_vs_base=q.get(name+'_add_sum',0)/max(1e-30,q[g+'_base_sum']),
                group_steps=q[g+'_move_nz'],probe_with_data=int(probe[src]>0),
                isolated_write=probe.get(name+'_written'),isolated_action=probe.get(name+('_prediction' if f=='wm' else '_action')),
                isolated_response=probe.get(name+'_diff')))
    save('mechanisms',effect);save('per_1k',bundles);save('first_of_pack',first)
    rows=[dict(end=u['k'],**r) for u in items('holdout') if u['k']<=stop for r in u['pairs']]
    for r in rows:r['k']=r['end']
    if rows:
        save('excluded_roots',rows)
        checks=[]
        for (k,axis),x in pd.DataFrame(rows).groupby(['end','axis']):
            for p,h in (('long',1),('turn',1),('long',3),('turn',3),('drive',None),('goal',None),('risk',None)):
                pred=f'pred_{p}_{h}' if h else p+'_pred';actual=f'real_{p}_{h}' if h else p+'_real'
                if pred not in x:continue
                subset=x.dropna(subset=[pred,actual])
                if subset.empty:continue
                y=subset[pred];t=subset[actual];mask=(t!=0);z=subset.net if p!='risk' else subset.incident
                checks.append(dict(k=k,stim_axis=axis,measure=p,h=h,n=len(t),maps=subset.m.nunique(),mae=(t-y).abs().mean(),
                    truth_moving=mask.sum(),ties=(mask&(y==0)).sum(),agree=(t*y>0).sum(),scene_changes=(z!=0).sum(),
                    scene_agree=(z*y>0).sum(),scene_tie=((z!=0)&(y==0)).sum()))
        save('held_scores',checks)
    cohort(stop)
    print('audited',stop,'per-period totals',[(r['name'],r['with_data'],r['grad'],r['merged'],r['group_steps']) for r in effect[-7:]])
def cohort(stop):
    learners={r['m']:r for r in items('enroll') if r['k']<stop}
    outcomes={(r['m'],r['gap']):r for r in items('follow') if r['check']<=stop}
    end=J/'proof/last_follow.json'
    if end.exists() and stop==350000:
        for r in json.loads(end.read_text()):outcomes[r['m'],r['gap']]=r
    if not learners:return
    draws={}
    for v in items('samples'):
        s=v['step']
        if s>stop:break
        for key in set(tuple(w) for w in v['new']):
            draws.setdefault((key[1],key[2]),Counter())[s]=1
    tables=[];rates=[]
    for gap in (1000,3000,10000,30000):
        q=Counter()
        for m,v in learners.items():
            k=v['k'];t=k+gap
            reg=dict(k=k,m=m,gap=gap,n=len(v['new']),frames=v['frames'],start=v['start'],end=v['end'],due=t)
            n=sum(z for s,z in draws.get((k,m),{}).items() if s<=t)
            reg['training_steps']=n
            if t>stop or (m,gap) not in outcomes:
                reg['state']='censored' if t>stop else 'waiting';q[reg['state']]+=1
            else:
                r=outcomes[m,gap];assert r['check']==t and r['k']==k and r['ids']==v['ids']
                harm=int(r['harm']);strict=int(r['joint'] and not harm)
                reg.update(state='measured',restored=r['restored'],target=r['target'],peers=r['peers'],joint=r['joint'],strict=strict,
                    net=r['net'],harm=harm,retaught=r['retaught'],sampled_again=r.get('sampled_again'))
                q.update(dict(scenes=1,cars=reg['n'],recovered=r['restored'],target=r['target'],joint=r['joint'],strict=strict,
                    no_new_harm=int(harm==0),net=r['net'],retaught=int(r['retaught']),with_samples=int(n>0),help_frames=v['frames']))
                if gap==30000 and (m,10000) in outcomes:
                    a=outcomes[m,10000]
                    ok=a['joint'] and not a['harm']
                    seen=[i for i in v['new'] if a['y'][i]==0]
                    q.update(dict(passed_10k=int(ok),both_10_30k=int(ok and strict),converted_cars_10k=len(seen),
                        kept_cars_30k=sum(r['y'][i]==0 for i in seen),lost_cars_30k=sum(r['y'][i]!=0 for i in seen)))
            tables.append(reg)
        rates.append(dict(gap=gap,total=len(learners),**q))
    save('registrations',tables);save('conversion',rates)
if __name__=='__main__':tally()
