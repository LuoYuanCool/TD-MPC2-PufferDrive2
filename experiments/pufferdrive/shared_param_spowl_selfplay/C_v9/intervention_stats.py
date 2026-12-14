"""CPU-only paired summaries for real first-action safety interventions. No model or simulator calls."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from C_v7.analysis_cv7 import draws_for, SEED, DRAWS
from common_sp import atomic_write_json
SPEC=json.loads((ROOT/'configs/interventions.json').read_text())
assert DRAWS==20000 and SEED==SPEC['seed']
STORE=ROOT/'artifacts/interventions'
TABLES=ROOT/'analysis/interventions'
GROUPS='ABCD'
MAIN=('natural','clean_frame','enriched')
DELTA=('cost_gain','incident_gain','safe_gain','collision_gain','offroad_gain','timeout_gain','frames_gain')
KEYS=('cost','incident','safe','collision','offroad','timeout','frames','speed','success')
BATCH=SPEC['batch']


def save(name,rows):
    df=pd.DataFrame(rows)
    out=TABLES/(name+'.csv')
    tmp=out.with_suffix('.partial')
    df.to_csv(tmp,index=False,float_format='%.11g')
    tmp.replace(out)
    return df


def read(name):
    return torch.load(STORE/name,map_location='cpu',weights_only=False)


def merge(parts):
    if isinstance(parts[0],dict):
        return {k:merge([v[k] for v in parts]) for k in parts[0]}
    return np.concatenate(parts,axis=0)


def masks(rows):
    out={k:rows[k].to_numpy(bool) for k in MAIN}
    dist=rows.start_goal_distance.to_numpy()
    for k in ('natural','clean_frame','enriched'):
        out[k+'_short_mid']=out[k]&(dist<100)
        out[k+'_long']=out[k]&(dist>=100)
        for cond in ('follow','merge','crossing','fast_long'):
            out[k+'_'+cond]=out[k]&rows[cond].to_numpy(bool)
        out[k+'_interaction']=out[k]&(dist<100)&rows[['follow','merge','crossing']].any(axis=1).to_numpy()
    for n in SPEC['pre_incident_steps']:
        out[f'enriched_t{n}']=out['enriched']&(rows.pre_steps.to_numpy()==n)
    return {k:m for k,m in out.items() if m.any()}


class Cluster:
    """Pooled vehicle/sample effects. Reuse the same scene counts across all paired comparisons."""
    def __init__(self,rows):
        self.rows=rows
        self.scopes=masks(rows)
        self.ids,self.draws=draws_for(rows.set_index(['scenario_id','track_id']))
        self.codes=self.ids.get_indexer(rows.scenario_id)
        assert len(self.ids)==256 and np.all(self.codes>=0)
        self.draws=np.ascontiguousarray(self.draws.T)

    def summarize(self,mask,metrics,ci_keys=()):
        """Input each variable as an array or as a tuple of snapshot-level numerators and denominators."""
        codes=self.codes[mask]
        rows=np.unique(codes)
        record={'n':len(codes),'n_scenes':len(rows)}
        if not len(rows):
            return record
        terms=[]; names=[]
        for name,val in metrics.items():
            if isinstance(val,tuple):
                x,y=(q[mask].astype(float) for q in val)
            else:
                x=val[mask].astype(float)
                y=np.isfinite(x).astype(float)
                x=np.where(y,x,0.)
            dn=y.sum()
            record[name]=float(x.sum()/dn) if dn else np.nan
            if name in ci_keys and dn:
                terms.extend((np.bincount(codes,weights=x,minlength=256)[rows],np.bincount(codes,weights=y,minlength=256)[rows]))
                names.append(name)
        if names:
            # Vectorized sums over all candidates of the sampled scenes. Empty denominators stay missing.
            values=np.stack(terms,axis=0)@self.draws[rows,1:]
            den=values[1::2]
            est=np.divide(values[::2],den,out=np.full_like(den,np.nan),where=den>0)
            lo,hi=np.nanquantile(est,[.025,.975],axis=1)
            for i,name in enumerate(names):
                record[name+'_lo']=lo[i];record[name+'_hi']=hi[i]
                record[name+'_draws']=int((den[i]>0).sum())
        return record


def norms(x):
    return np.linalg.norm(x.astype(float),axis=-1)


def cosine(a,b):
    n=norms(a)*norms(b)
    valid=(norms(a)>SPEC['min_gradient_norm'])&(norms(b)>SPEC['min_gradient_norm'])
    return np.divide((a.astype(float)*b.astype(float)).sum(-1),n,out=np.full_like(n,np.nan),where=valid).clip(-1,1)


def gain(left,right):
    """Positive improvement for lower risk or more safe arrivals."""
    return {k+'_gain':(left[k].astype(float)-right[k].astype(float))*(1 if k in ('safe','success','speed') else -1)
            for k in KEYS}


def attribute(new,ref):
    a,b=new['incident'],ref['incident']
    both=a&b
    avoided=~a&b
    return dict(avoided=avoided,added=a&~b,both_accident=both,both_clean=~a&~b,
                lower_both=both&(new['cost']<ref['cost']-1e-12),higher_both=both&(new['cost']>ref['cost']+1e-12),
                shorter_both=both&(new['frames']<ref['frames']),longer_both=both&(new['frames']>ref['frames']),
                prevented_to_timeout=avoided&new['timeout'],prevented_to_new_timeout=avoided&new['timeout']&~ref['timeout'],
                cost_gain_both=both*(ref['cost']-new['cost']),cost_gain_prevented=avoided*ref['cost'],
                cost_gain_added=-(a&~b).astype(float)*new['cost'])


def get_outcomes(raw):
    o=raw['outcomes']
    rnd={k:np.mean([o['rand'+str(i)][k] for i in range(SPEC['random_repeats'])],axis=0) for k in KEYS}
    return o,rnd


def add_effects(cl,raw,details,effects,gradients,directions,contrasts):
    o,random=get_outcomes(raw)
    a=raw['actions']; base=o['base'];g=raw['grad']
    all_rows=np.ones(len(cl.rows),bool)
    feasible={k:(a[k]!=a['base']).any(-1) for k in a}
    methods=[key for key in g if key in raw['values']]
    for scope,selected in cl.scopes.items():
        wide=scope in MAIN
        def effect(method,boundary,left,right,eligible,attribute_events=True):
            chosen=selected & eligible
            if not chosen.any():
                return
            x=gain(left,right)
            x.update({k+'_reference':right[k] for k in KEYS})
            x.update({k+'_action':left[k] for k in KEYS})
            record=dict(**details,scope=scope,method=method,boundary=boundary)
            if attribute_events:
                causes=attribute(left,right)
                record.update({k:int(v[chosen].sum()) for k,v in causes.items() if v.dtype==bool})
                x.update({k:v for k,v in causes.items() if v.dtype!=bool})
                if not np.allclose(sum(v for k,v in causes.items() if k.startswith('cost_gain_')),x['cost_gain'],atol=1e-12,rtol=0):
                    raise ValueError('Inconsistent cost decomposition')
            record.update(cl.summarize(chosen,x,DELTA if wide else ()))
            effects.append(record)

        effect('random','all_vs_base',random,base,all_rows,False)
        if 'own_actor' in o:
            effect('own_actor','all_vs_base',o['own_actor'],base,all_rows)
        for m in methods:
            fwd,rev=m+'_decrease',m+'_reverse'
            ok,back=feasible[fwd],feasible[rev]
            p,r=o[fwd],o[rev]
            effect(m,'all_vs_base',p,base,all_rows)
            effect(m,'reverse_vs_base',r,base,all_rows)
            effect(m,'feasible_vs_random',p,random,ok,False)
            effect(m,'two_sided_vs_reverse',p,r,ok&back)
            effect(m,'feasible_vs_base',p,base,ok)
            local=m[0]+'0'
            angle=cosine(g[m],g[local])
            n=norms(g[m])
            metrics=dict(norm=n,cos_local=angle,conflict_local=np.where(np.isfinite(angle),angle<0,np.nan),
                         nearzero=n<=SPEC['min_gradient_norm'],pred=raw['values'][m].ravel(),
                         blocked=~ok,feasible=ok,both=ok&back,only_decrease=ok&~back,
                         only_reverse=~ok&back,neither=~ok&~back,
                         displacement=norms(a[fwd]-a['base']))
            gradients.append(dict(**details,scope=scope,method=m,median_norm=float(np.median(n[selected])),
                                 n_feasible=int((selected&ok).sum()),n_both=int((selected&ok&back).sum()),
                                 **cl.summarize(selected,metrics,('norm','cos_local','feasible') if wide else ())))
        pairs=[('P0','Q0')]
        if 'M0' in methods:
            pairs.extend([('M0','Q0'),('P0','M0'),('component_P','component_M')])
        for l,r in pairs:
            c=cosine(g[l],g[r])
            x=dict(cos=c,conflict=np.where(np.isfinite(c),c<0,np.nan),norm_left=norms(g[l]),norm_right=norms(g[r]))
            if not l.startswith('component'):
                common=feasible[l+'_decrease']&feasible[r+'_decrease']
                diff=norms(a[l+'_decrease']-a[r+'_decrease'])
                left=o[l+'_decrease'];right=o[r+'_decrease']
                x.update(dict(feasible_pair=common,different_action=np.where(common,diff>1e-6,np.nan),
                              action_gap=np.where(common,diff,np.nan),
                              different_incident=np.where(common,left['incident']!=right['incident'],np.nan),
                              different_cost=np.where(common,abs(left['cost']-right['cost'])>1e-12,np.nan)))
            else:
                x['joint_residual']=norms(g[l]+g[r]-g['Q0'])
            directions.append(dict(**details,scope=scope,left=l,right=r,**cl.summarize(selected,x,('cos','conflict') if wide else ())))
        if not wide:
            continue
        for series in ('P','Q'):
            eligible=np.logical_and.reduce([feasible[series+str(h)+'_decrease'] for h in (0,1,3)])
            for h in (1,3):
                left=series+str(h);right=series+'0'
                for name,use in [('all',all_rows),('common_feasible_h013',eligible)]:
                    x=gain(o[left+'_decrease'],o[right+'_decrease'])
                    contrasts.append(dict(**details,scope=scope,boundary=name,left=left,right=right,**cl.summarize(selected&use,x,DELTA)))
        for l,r in pairs:
            if l.startswith('component'):
                continue
            use=feasible[l+'_decrease']&feasible[r+'_decrease']
            for name,cond in [('all',all_rows),('common_feasible',use)]:
                x=gain(o[l+'_decrease'],o[r+'_decrease'])
                contrasts.append(dict(**details,scope=scope,boundary=name,left=l,right=r,**cl.summarize(selected&cond,x,DELTA)))


def deduplicate(a):
    keep=np.ones(a.shape[:2],bool)
    for i in range(1,a.shape[1]):
        keep[:,i]=~(a[:,:i]==a[:,i:i+1]).all(-1).any(1)
    return keep


def select(scores,labels,keep,name,actor):
    # A true M label exists only for positive branches. This restriction is never used for action selection.
    y=labels['incident' if name[0]=='P' else 'cost'].astype(float)
    action_valid=keep & labels['incident'] if name[0]=='M' else keep
    chosen=(scores==np.where(keep,scores,np.inf).min(1,keepdims=True))&keep
    weight=chosen/chosen.sum(1,keepdims=True)
    result={k:(weight*labels[k]).sum(-1) for k in KEYS}
    baseline={k:labels[k][:,0] for k in KEYS}
    own={k:labels[k][:,actor] for k in KEYS}
    gain_ref=gain(result,baseline)
    gain_actor=gain(result,own)
    i,j=np.triu_indices(keep.shape[1],1)
    # Fold by snapshot; never bootstrap individual pairs.
    n=np.zeros(len(y)); hits=np.zeros(len(y));nt=np.zeros(len(y));tied=np.zeros(len(y))
    for start in range(0,len(y),256):
        ix=slice(start,start+256)
        delta=y[ix,i]-y[ix,j]
        valid=action_valid[ix,i]&action_valid[ix,j]
        diff=valid&(abs(delta)>1e-12)
        pred=scores[ix,i]-scores[ix,j]
        n[ix]=diff.sum(1);nt[ix]=valid.sum(1)
        tied[ix]=(diff&(pred==0)).sum(1)
        hits[ix]=(diff&(pred*delta>0)).sum(1)+.5*tied[ix]
    stats=dict(**gain_ref,**{k+'_vs_own_actor':v for k,v in gain_actor.items()},
               selected_cost=result['cost'],selected_incident=result['incident'],selected_safe=result['safe'],
               selected_timeout=result['timeout'],unique_candidates=keep.sum(1),distinguishable=n>0,
               mean_rank_accuracy=(hits,n),snapshot_accuracy=np.divide(hits,n,out=np.full_like(hits,np.nan),where=n>0),
               true_tie_rate=(nt-n,nt),pred_tie_rate=(tied,n),min_score_tie=chosen.sum(1)>1)
    for k in ('cost','incident','safe'):
        val=labels[k].astype(float)
        oracle=np.where(keep,val,np.inf).min(1) if k!='safe' else np.where(keep,val,-np.inf).max(1)
        stats['regret_'+k]=(result[k]-oracle)*(-1 if k=='safe' else 1)
    return stats,dict(distinct=(n>0),pairs=n,total=nt,ties=tied),weight


def summarize_selection(cl,data,ranking,g,protocol,selection,contrasts,paired):
    if protocol=='common':
        actions=ranking['common']['actions']
        keep=ranking['common']['keep']
        labels=ranking['common']['outcomes']
        actor=ranking['actors'][g]
    else:
        actions=np.stack(list(data['actions'].values()),1)
        keep=deduplicate(actions)
        labels={k:np.stack([item[k] for item in data['outcomes'].values()],1) for k in KEYS}
        actor=0
    raw={}; weights={}
    for method,q in ranking['scores'][g][protocol].items():
        stats,counts,weights[method]=select(q,labels,keep,method,actor)
        raw[method]=stats
        for scope,m in cl.scopes.items():
            intervals=(*DELTA,'cost_gain_vs_own_actor','incident_gain_vs_own_actor','safe_gain_vs_own_actor',
                       'mean_rank_accuracy','snapshot_accuracy','distinguishable','regret_cost','regret_incident')
            counts_sum={k:int(v[m].sum()) for k,v in counts.items()}
            selection.append(dict(group=g,protocol=protocol,scope=scope,method=method,
                                  n_distinguishable=counts_sum['distinct'],n_pairs=counts_sum['pairs'],
                                  n_possible_pairs=counts_sum['total'],n_predicted_ties=counts_sum['ties'],
                                  **cl.summarize(m,stats,intervals if scope in MAIN else ())))
    if protocol=='common':
        paired[g]=raw
    for left,right in [('P0','Q0'),('Q1','Q0'),('Q3','Q0'),('P1','P0'),('P3','P0')]:
        x={k:raw[left][k]-raw[right][k] for k in DELTA}
        x['different_choices']=np.any(weights[left]!=weights[right],axis=1)
        x['winner_distance']=norms(((weights[left]-weights[right])[...,None]*actions).sum(1))
        if left[0]==right[0]:
            num1,den1=raw[left]['mean_rank_accuracy']
            num2,den2=raw[right]['mean_rank_accuracy']
            assert np.array_equal(den1,den2)
            x['accuracy_diff']=(num1-num2,den1)
        for scope in MAIN:
            contrasts.append(dict(group=g,protocol=protocol,scope=scope,left=left,right=right,
                                  boundary='candidate_minimum',**cl.summarize(cl.scopes[scope],x,x)))


def paired_models(cl,paired,contrasts):
    for left,right in [('B','A'),('D','C'),('C','A'),('D','B')]:
        for method in ('P0','Q0','P1','Q1','P3','Q3'):
            r,s=paired[left][method],paired[right][method]
            num1,den1=r['mean_rank_accuracy']
            num2,den2=s['mean_rank_accuracy']
            assert np.array_equal(den1,den2)
            x={k:r[k]-s[k] for k in DELTA}
            x['accuracy_diff']=(num1-num2,den1)
            for scope in MAIN:
                contrasts.append(dict(group=left+'-'+right,protocol='common',scope=scope,left=method,right=method,
                                      boundary='paired_candidate_minimum',**cl.summarize(cl.scopes[scope],x,x)))


def loads(cl,group):
    paths=[STORE/f'{group}_{i:04d}.pt' for i in range(0,len(cl.rows),BATCH)]
    parts=[read(p.name) for p in paths]
    if not np.array_equal(cl.rows.snapshot,np.concatenate([p['ids'] for p in parts])):
        raise ValueError('Mismatched snapshots in '+group)
    if group=='rank':
        arms=parts[0]['common']['arms']
        if not all(c['common']['arms']==arms for c in parts):
            raise ValueError('Reordered arms in common pool')
        for part in parts:
            del part['common']['arms']
        out=merge([dict(common=x['common'],scores=x['scores']) for x in parts])
        out['actors']={g:arms.index((g,'own_actor')) for g in GROUPS}
        return out
    if not all(c['group']==group for c in parts):
        raise ValueError('Cross-group branch file')
    timing={}
    for protocol in ('own','common'):
        timing[protocol]={h:sum(x['raw'][protocol]['seconds'][h] for x in parts) for h in [0,1,3]}
        for p in parts:
            del p['raw'][protocol]['seconds']
    return merge([p['raw'] for p in parts]),timing


def calculate():
    rows=pd.read_csv(TABLES/'snapshots.csv',dtype={'scenario_id':str})
    cl=Cluster(rows)
    ranking=loads(cl,'rank')
    effects=[]; gradients=[]; directions=[];contrasts=[]; selection=[]
    paired={};timings=[];probe=[];matching=[];perturbed={}
    for g in GROUPS:
        raw,t=loads(cl,g)
        j=json.loads((TABLES/f'{g}_probe.json').read_text())
        w=j['used']
        probe.append(dict(group=g,train_maps=len(j['train_maps']),heldout_maps=len(j['heldout_maps']),
                          heldout_frames=w['frames'],train_frames=j['train_frames'],epochs=len(j['train_ce']),
                          updates=j['updates'],fit_seconds=j['fit_seconds'],joint_nll=w['joint_nll'],
                          **{k+'_'+f:w[k][f] for k in ('e','u','s','incident_end') for f in ('actual','predicted','brier','ece')}))
        for protocol in ('common','own'):
            for h,seconds in t[protocol].items():
                timings.append(dict(group=g,protocol=protocol,horizon=h,seconds=seconds,n=len(rows),
                                    ms_per_pair_gradient=1e3*seconds/len(rows)))
            identity=dict(group=g,protocol=protocol)
            add_effects(cl,raw[protocol],identity,effects,gradients,directions,contrasts)
            summarize_selection(cl,raw[protocol],ranking,g,protocol,selection,contrasts,paired)
        common=raw['common']['outcomes']
        perturbed[g]={m:common[m+'_decrease'] for m in ('P0','Q0','P1','Q1','P3','Q3')}
        actual=common['base']
        for scope,m in cl.scopes.items():
            match_safe=(actual['safe']==rows.reference_safe.to_numpy())
            match_cost=np.isclose(actual['cost'],rows.reference_G.to_numpy(),rtol=0,atol=1e-6)
            matching.append(dict(group=g,scope=scope,n=int(m.sum()),matched_safe=int(match_safe[m].sum()),
                                 matched_cost=int(match_cost[m].sum()),mean_absolute_cost_diff=float(abs(
                                     actual['cost'][m]-rows.reference_G.to_numpy()[m]).mean())))
        print('native statistics complete for',g,flush=True)
    paired_models(cl,paired,contrasts)
    for left,right in [('B','A'),('D','C'),('C','A'),('D','B')]:
        for method in perturbed[left]:
            x=gain(perturbed[left][method],perturbed[right][method])
            for scope in MAIN:
                contrasts.append(dict(group=left+'-'+right,protocol='common',scope=scope,left=method,right=method,
                                      boundary='paired_perturbation',**cl.summarize(cl.scopes[scope],x,DELTA)))
    return {k:save(k,v) for k,v in dict(effects=effects,gradients=gradients,directions=directions,contrasts=contrasts,
                     selection=selection,timing=timings,probe_fit=probe,matching=matching).items()}


if __name__=='__main__':
    from C_v9.intervention_report import render
    render(calculate())
