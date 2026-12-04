from pathlib import Path
from itertools import combinations
import numpy as np,pandas as pd
from scipy.stats import rankdata
from behavior import RAW,RUN,write,array,vstats

def pearson(x,y):
    x=np.asarray(x);y=np.asarray(y)
    return float(np.corrcoef(x,y)[0,1]) if len(x)>1 and np.std(x)>1e-10 and np.std(y)>1e-10 else np.nan

def ranks(groups,column,truth):
    rho=[];agree=[];gap=[];informative=[];pair_hits=[];clear_rho=[];danger=[];centx=[];centy=[];ties=0; eps=1e-6
    for _,g in groups:
        x=g[column].to_numpy();y=g[truth].to_numpy()
        centx.extend(x-x.mean());centy.extend(y-y.mean())
        if np.ptp(y)<=eps:ties+=1;continue
        top=np.flatnonzero(x>=x.max()-eps);best=y.max();loss=best-y[top].mean()
        agree.append(np.mean(y[top]>=best-eps));gap.append(loss)
        r=pearson(rankdata(x),rankdata(np.round(y,6)))
        if np.isfinite(r):rho.append(r)
        if np.ptp(y)>=.05:
            informative.append((np.mean(y[top]>=best-eps),loss))
            if np.isfinite(r):clear_rho.append(r)
        for i,j in combinations(range(len(g)),2):
            if abs(y[i]-y[j])>.05:pair_hits.append(((x[i]-x[j])*(y[i]-y[j])>0))
            bad=(g['collision']|g['offroad']).to_numpy()
            if bad[i]!=bad[j]:danger.append(bool((x[i]-x[j])*(int(bad[i])-int(bad[j]))>0))
    rng=np.random.default_rng(188)
    boot=np.asarray(rho)[rng.integers(len(rho),size=(4000,len(rho)))].mean(1) if rho else []
    return dict(n=len(groups),all_true_ties=ties,ranked=len(rho),spearman=np.mean(rho) if rho else None,
       spearman_ci=np.quantile(boot,[.025,.975]) if len(boot) else None,
       top_correct=np.mean(agree) if agree else None,regret=np.mean(gap) if gap else None,
       reliable_states=len(informative),reliable_mean=np.mean(informative,axis=0) if informative else None,
       reliable_spearman=np.mean(clear_rho) if clear_rho else None,
       meaningful_pairs=len(pair_hits),meaningful_pair_accuracy=np.mean(pair_hits) if pair_hits else None,
       danger_pairs=len(danger),danger_ranked_above=np.mean(danger) if danger else None,
       within_state_pearson=pearson(centx,centy))

def run():
    b=pd.read_csv(RAW/'real-branches.csv');S=pd.read_csv(RAW/'state-values.csv')
    detail=pd.read_csv(RAW/'search-rounds.csv')
    main=array('ego.npz').set_index(['map_id','t'])
    S=S.join(main[['lead_gap','near_dist','event','signed_before']],on=['map_id','t'])
    out={}
    for duration in (1,3):
        base=b[(b.forced_steps==duration)&(b.action!='selected')].copy()
        base['true_z_boot']=.95**3*(base.steps>3)*base.true_latent_terminal_q
        base['real_reward_model_boot']=base.real_h3+base.pred_boot
        base['model_reward_real_tail']=base.pred_h3+base.real_tail
        base['real_reward_true_z_boot']=base.real_h3+base.true_z_boot
        base=base.merge(S[['map_id','lead_gap','near_dist','event','signed_before']],on='map_id',validate='many_to_one')
        g=[(m,c.drop_duplicates(['longitudinal','steering'])) for m,c in base.groupby('map_id')]
        g=[(m,c) for m,c in g if len(c)>1]
        ranking={}
        if duration==1:
            ranking['q']=ranks(g,'direct_q','real_return')
            ranking['q_early']=ranks([(m,c) for m,c in g if c.t.iloc[0]<=30],'direct_q','real_return')
            ranking['each_head']=[ranks(g,'q'+str(k),'real_return')['spearman'] for k in range(5)]
        else:
            for key,gt in [('model_score','real_return'),('pred_h3','real_h3'),('pred_boot','real_tail'),
                ('true_z_boot','real_tail'),('real_reward_model_boot','real_return'),('model_reward_real_tail','real_return'),
                ('real_reward_true_z_boot','real_return')]:
                ranking[key]=ranks(g,key,gt)
        summed=base.groupby('action').agg(dict(direct_q='mean',q_ensemble_sd='mean',pred_h3='mean',pred_boot='mean',
            model_score='mean',real_return='mean',real_h3='mean',real_tail='mean',collision='mean',offroad='mean',
            goal='sum',short_collision='sum',short_offroad='sum',h3_speed='mean',h3_progress='mean')).to_dict(orient='index')
        piv=base.pivot(index='map_id',columns='action')
        delta={k:piv[k].brake-piv[k].speed_up for k in ['direct_q','pred_h3','pred_boot','model_score','real_return','real_h3','real_tail','true_z_boot']}
        diffs={}
        for name,mask in [('all',np.ones(len(piv),bool)),('early',(piv.t.brake<=30).values),
                          ('slow_clear',((piv.initial_speed.brake<1)&(piv.lead_gap.brake>=10)&(piv.near_dist.brake>=5)&(piv.event.brake==0)).values)]:
            if not mask.any():continue
            diffs[name]=dict(n=sum(mask),mean={k:v[mask].mean() for k,v in delta.items()},
                 brake_preferred={k:(v[mask]>1e-6).mean() for k,v in delta.items()},
                 clear_return_ties=(abs(delta['real_return'][mask])<=1.e-6).sum(),
                 brake_score_with_worse_real=((delta['model_score'][mask]>1e-6)&(delta['real_return'][mask]<-.05)).sum(),
                 brake_q_with_worse_real=((delta['direct_q'][mask]>1e-6)&(delta['real_return'][mask]<-.05)).sum(),
                 speed_gain=(piv.h3_speed.speed_up[mask]-piv.h3_speed.brake[mask]).mean(),
                 progress_gain=(piv.h3_progress.speed_up[mask]-piv.h3_progress.brake[mask]).mean(),
                 short_incidents_accel=(piv.short_collision.speed_up[mask]|piv.short_offroad.speed_up[mask]).sum(),
                 short_incidents_brake=(piv.short_collision.brake[mask]|piv.short_offroad.brake[mask]).sum())
        spread=base.groupby('map_id').direct_q.agg(lambda x:x.max()-x.min())
        qdist=dict(range=vstats(spread),ensemble_sd=vstats(base.q_ensemble_sd),all_q=vstats(base.direct_q),
            real=vstats(base.real_return),global_corr=pearson(base.direct_q,base.real_return),
            global_bias=(base.direct_q-base.real_return).mean())
        out[duration]=dict(aggregates=summed,rank=ranking,brake_minus_accelerate=diffs,qdist=qdist)
    out['planner']=dict(n=len(S),strata=S.stratum.value_counts().to_dict(),first=int(S['first'].sum()),
        nonzero_first_warm=(S.loc[S['first'],'warm_start_absmax']>0).sum(),
        same_draw_scalar_exact=((S.trace_scalar_max_delta<1e-5)).sum(), scalar_error=vstats(S.trace_scalar_max_delta),
        scalar_max=S.trace_scalar_max_delta.max(),prior_mu_long=vstats(S.actor_mean_long),prior_mu_steer=vstats(S.actor_mean_steer),
        mean_elite_rank=S.selected_elite_rank.mean(),median_elite_rank=S.selected_elite_rank.median(),
        prior_mu_long_negative=(S.actor_mean_long<-.05).mean(),actual_long_negative=(S.mppi_long<-.05).mean(),
        iterations={f'{int(i)}-{k}':g[['long_mean','long_sd','steer_mean','steer_sd','negative','positive','near_zero',
                          'saturated_long','saturated_steer']].mean().to_dict() for (i,k),g in detail.groupby(['round','group'])})
    effect=pd.read_csv(RAW/'action-latent-effects.csv')
    keep=effect[effect.effect_true>1e-7]
    out['latent_actions']=dict(n=len(keep),cosine=vstats(keep.cosine),positive=(keep.cosine>0).mean(),
        true_norm=vstats(keep.effect_true),pred_norm=vstats(keep.effect_pred),median_ratio=np.median(keep.effect_pred/keep.effect_true))
    write('fork-results.json',out)
if __name__=='__main__':run()
