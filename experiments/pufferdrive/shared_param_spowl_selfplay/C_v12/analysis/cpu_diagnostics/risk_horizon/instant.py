from shared import *

def run(w):
    g,k='D1',300000
    f=inputs.folder(g,k)
    data=inputs.cars(g,k)
    with np.load(f/'readout_frames.npz',allow_pickle=False) as x:
        t,e,reached,limit,sc,tr=(x[key] for key in ('tick','event','reached','true_time_limit','scenario_id','track_id'))
        v,s,first,typ,valid=inputs.complete_indices(t,e,reached,limit,[sc,tr])
        assert np.array_equal(valid,x['clean_before'])
        assert np.array_equal(x['joint_class'],2*(e!=0).astype(int)+reached)
        j=x['joint_probs'].astype(float)
        assert j.shape==(len(t),4) and np.allclose(j.sum(1),1.)
        q=j[valid,2:].sum(1)
    ids=pd.MultiIndex.from_arrays([sc[s],tr[s]])
    assert ids.is_unique and len(ids)==len(data)
    a=data.loc[ids]
    assert np.array_equal(np.where(first==999,-1,first),a.first_incident_tick)
    assert np.array_equal(a.episode_length,np.diff(np.r_[s,len(e)]))
    ix=np.unique(sc[valid],return_inverse=True)[1]
    assert ix.max()==255
    y=e[valid]!=0
    assert y.sum()==a.incident.sum()
    lead=first[v[valid]]-t[valid]
    dist=a.start_goal_distance.to_numpy()[v[valid]]
    err=(q-y)**2
    pos,neg=err*y,err*(~y)
    rows=[]
    def row(kind,label,sel):
        n=int(sel.sum())
        yt=y[sel];p=q[sel];m=int(yt.sum())
        r=dict(model=g,step=k,kind=kind,label=label,frames=n,incidents=m,negative=n-m)
        rows.append(r)
        if n==0:return r
        rate=m/n
        r.update(mean=p.mean(),min=p.min(),max=p.max(),rate=rate,
                 bs=err[sel].mean(),pos_sum=pos[sel].sum(),neg_sum=neg[sel].sum(),
                 pos_bs=pos[sel].sum()/n,neg_bs=neg[sel].sum()/n,
                 pos_within=pos[sel].sum()/m if m else None,
                 neg_within=neg[sel].sum()/(n-m) if n!=m else None,
                 neg_per_all=neg[sel].sum()/len(y),neg_share=neg[sel].sum()/neg.sum())
        assert abs(r['bs']-r['pos_bs']-r['neg_bs'])<1e-14
        if kind in ('reference','initial_distance'):
            r.update(zero=rate,constant=rate*(1-rate),ap=ap(yt,p,np.ones(n)),ap_baseline=rate)
            if 0<rate<1:r.update(skill=1-r['bs']/r['constant'])
        return r
    r=row('reference','all',np.ones(len(y),bool))
    r.update(raw_frames=len(t),same_step=int((reached[valid]&y).sum()))
    n,hit,pred,ps,ns=(w@aggregate(ix,x) for x in (np.ones(len(y)),y,q,pos,neg))
    rate=hit/n
    bs=(ps+ns)/n
    c=rate*(1-rate)
    for key,point,draw in [('rate',r['rate'],rate),('mean',r['mean'],pred/n),
            ('zero',r['zero'],rate),('bs',r['bs'],bs),('constant',r['constant'],c),
            ('bs_minus_zero',r['bs']-r['zero'],bs-rate),('bs_minus_constant',r['bs']-r['constant'],bs-c),
            ('skill',r['skill'],1-bs/c),('ap',r['ap'],rank_scores(ix,q,y,w))]:
        interval(r,key,point,draw)
    order=np.argsort(-q,kind='stable')
    for b,block in enumerate(np.array_split(order,10),1):
        row('decile_high_first',b,np.isin(np.arange(len(y)),block))
    top=int(np.ceil(len(y)*.01))
    mask=np.zeros(len(y),bool);mask[order[:top]]=True
    row('rank','top_1pct',mask)
    row('rank','rest',~mask)
    for i,label in enumerate(('<25','25-50','50-100','>=100')):
        row('initial_distance',label,np.searchsorted([25,50,100],dist,side='right')==i)
    for lo,hi in ((0,0),(1,1),(2,2),(3,3),(4,6)):
        for code,name in ((0,'all'),(1,'collision'),(2,'offroad')):
            row('lead_'+name,f'{lo}-{hi}',(lead>=lo)&(lead<=hi)&((typ[v[valid]]==code) if code else True))
    save(pd.DataFrame(rows),OUT/'immediate.csv')
    print('D1 instant',r,flush=True)
