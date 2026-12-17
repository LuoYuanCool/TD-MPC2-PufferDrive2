"""Incremental O1 comparisons using only models in both M4 archives."""
from stats_m4 import W,by_scene,ci,save
from setup_m4 import *

def compare(v,keys):
    old=pd.read_csv(OUT.parent/'vehicle_changes.csv',dtype={'scenario_id':str})
    data=[];vehicles=[]
    for c,g in keys:
        rows=lambda d:d[(d.cohort==c)&(d.group==g)].set_index(KEY).sort_index()
        before=rows(old)
        if before.empty:continue
        now=rows(v)
        assert now.index.equals(before.index)
        assert before.O0_edit_slots.equals(now.O0_fast_slots)
        assert before.O0_edit_frames.equals(now.O0_fast_frames)
        fixed=[k for k in before.columns if k.startswith('O0_') and k not in ('O0_edit_slots','O0_edit_frames','O0_first_edit','O0_reverse_slots','O0_reverse_frames','O0_first_reverse','O0_clean_edits')]
        for k in fixed:assert now[k].equals(before[k]),(c,g,k)
        assert now.O0_low_only_frames.sum()+now.O0_fast_frames.sum()==now.O0_edit_frames.sum()
        for arm in ['O0','O1']:
            assert (now[arm+'_low_slots']+now[arm+'_fast_slots']==now[arm+'_edit_slots']).all()
            assert (now[arm+'_edit_slots']+now[arm+'_full_nohistory_slots']==now[arm+'_full_slots']).all()
        si=now.index.get_level_values('scenario_id').factorize(sort=True)[0]
        out=now[['cohort','group','map_id','O0_low_slots','O0_fast_slots','O0_outcome','O1_outcome']].copy()
        out['prior_O1_outcome']=before.O1_outcome
        for metric in ['safe_success','incident','dnf','collision','offroad','success','direct']:
            k='O1_'+metric
            a,b=before[k].astype(int),now[k].astype(int)
            out['prior_'+k]=a
            out[k]=b
            draw=W@np.stack([by_scene(si,np.ones(len(b))),by_scene(si,b-a)],axis=1)
            data.append(dict(cohort=c,group=g,metric=metric,n=len(b),o0_inconsistent=0,
                O0=now['O0_'+metric].sum(),prior_O1=a.sum(),full_O1=b.sum(),gained=(b>a).sum(),lost=(b<a).sum(),
                diff=b.sum()-a.sum(),delta=100*(b-a).mean(),**ci(100*draw[:,1]/draw[:,0])))
        vehicles.append(out.reset_index())
    save(pd.concat(vehicles),'threshold_cars.csv')
    data=pd.DataFrame(data)
    save(data,'threshold_compare.csv')
    return data[data.metric=='safe_success']

def coverage(v,keys):
    out=[]
    for c,g in keys:
        d=v[(v.cohort==c)&(v.group==g)]
        for arm in ('O0','O1'):
            with np.load(OUT/'rollouts'/f'{c}_{g}'/f'{arm}.npz') as f:
                init=f['tick']==0
                low,high,ed,unknown,full=[f[k+'_slots'] for k in ('low','fast','edit','full_nohistory','full')]
                assert (low+high==ed).all() and (ed+unknown==full).all() and (ed[init]==0).all()
                assert low.sum()==d[arm+'_low_slots'].sum() and high.sum()==d[arm+'_fast_slots'].sum()
                out.append(dict(cohort=c,group=g,arm=arm,vehicles=len(d),decision_frames=len(init),
                    full_slots=full.sum(),low_slots=low.sum(),sub005_slots=f['tiny_slots'].sum(),fast_slots=high.sum(),edits=ed.sum(),
                    low_only_frames=((low>0)&(high==0)).sum(),mixed_frames=((low>0)&(high>0)).sum(),
                    fast_only_frames=((low==0)&(high>0)).sum(),edit_frames=(ed>0).sum(),
                    initial_no_history_slots=unknown[init].sum(),later_no_history_slots=unknown[~init].sum(),
                    initial_no_history_frames=(unknown[init]>0).sum(),later_no_history_frames=(unknown[~init]>0).sum(),
                    unaccounted=int((full-ed-unknown).sum())))
    data=pd.DataFrame(out)
    save(data,'coverage.csv')
    return data.set_index(['cohort','group','arm'])

