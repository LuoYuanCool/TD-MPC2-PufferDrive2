"""Descriptive cross-cohort estimates. Stratify on the original scene lists."""
from stats_m4 import m1, np, pd, COHORTS, KEY, DRAWS, by_scene, ci, save, W

def extra_tables(v,gs):
    rng=np.random.default_rng(m1.SEED)
    w=np.concatenate([rng.multinomial(256,np.full(256,1./256),size=DRAWS).astype('d') for _ in COHORTS],1)
    assert np.array_equal(w[:,:256],W) and v.scenario_id.nunique()==768
    scene_sets=[sorted(v.loc[v.cohort==c,'scenario_id'].unique()) for c in COHORTS]
    ix=pd.Index(sum(scene_sets,[]))
    metrics=['safe_success','incident','dnf','collision','offroad','success','direct']
    trans=[];results=[];draws={};point={}
    for g in gs:
        d=v[v.group==g]
        ids=ix.get_indexer(d.scenario_id)
        assert ids.min()>=0
        cols=[np.bincount(ids,minlength=768)]
        for key in metrics:
            x=d['O1_'+key].to_numpy(int)-d['O0_'+key].to_numpy(int)
            cols.append(np.bincount(ids,weights=x,minlength=768))
        mat=np.stack(cols,axis=1)
        bs=w@mat
        draws[g]=100.*bs[:,1:]/bs[:,:1]
        point[g]=100.*mat.sum(0)[1:]/len(d)
        for j,key in enumerate(metrics):
            a,b=d['O0_'+key],d['O1_'+key]
            results.append(dict(model=g,vehicles_per_model=len(d),models=1,metric=key,O0_n=a.sum(),O1_n=b.sum(),
                delta_count=b.sum()-a.sum(),delta_pp=point[g][j],**ci(draws[g][:,j])))
        for c in COHORTS:
            t=d[d.cohort==c]
            si=t.scenario_id.factorize(sort=True)[0]
            flags=dict(rescued=t.rescued,lost=t.lost,avoided_incident=t.O0_incident&~t.O1_incident,
                new_incident=~t.O0_incident&t.O1_incident,avoided_direct=t.O0_direct&~t.O1_direct,
                new_direct=~t.O0_direct&t.O1_direct,exposure_added=t.exposure_added,exposure_removed=t.exposure_removed)
            for tag,mask in [('all',np.ones(len(t),bool)),('O0_exposed',t.O0_exposed),('O0_unexposed',~t.O0_exposed)]:
                cols=[by_scene(si,mask)]+[by_scene(si,mask&q) for q in flags.values()]
                bs=W@np.stack(cols,1)
                for j,k in enumerate(flags,1):
                    trans.append(dict(group=g,cohort=c,subset=tag,transition=k,vehicles=mask.sum(),
                        count=int(sum(cols[j])),rate_pct=100*sum(cols[j])/mask.sum(),**ci(100*m1.ratio(bs[:,j],bs[:,0]))))
    for family in 'BD':
        group=[g for g in gs if g[0]==family]
        avg=np.mean([draws[g] for g in group],axis=0)
        for j,key in enumerate(metrics):
            sub=[x for x in results if x['model'] in group and x['metric']==key]
            results.append(dict(model=family+'_mean',vehicles_per_model=len(d),models=len(group),metric=key,
                O0_n=np.mean([x['O0_n'] for x in sub]),O1_n=np.mean([x['O1_n'] for x in sub]),
                delta_count=np.mean([x['delta_count'] for x in sub]),delta_pp=np.mean([point[g][j] for g in group]),**ci(avg[:,j])))
    res=pd.DataFrame(results)
    save(res,'combined.csv');save(pd.DataFrame(trans),'transitions.csv')
    return res.set_index(['model','metric'])

