"""Paired archive and trajectory checks; observations and traffic reference different instants."""
from base import *
rows=[];links=[];speeds=[];cars=[];audit=[]
cats=['unknown','controlled','static','mobile_replay','still_replay']
def describe(x,group,phase,kind,metric):
    v=x[np.isfinite(x)].astype('d')
    stats=dict(group=group,phase=phase,kind=kind,metric=metric,n=len(v),missing=len(x)-len(v))
    if len(v):
        stats.update(mean=v.mean(),mae=abs(v).mean(),q05=np.quantile(v,.05),median=np.median(v),q95=np.quantile(v,.95),
                     abs_p50=np.median(abs(v)),abs_p95=np.quantile(abs(v),.95),abs_max=abs(v).max(),near_zero=(abs(v)<=.05).sum())
    speeds.append(stats)

def category(x):
    m=x[...,0];speed=np.hypot(x[...,10],x[...,11])
    return np.select([m==1,m==2,(m==3)&(speed>=1),(m==3)&(speed<1)],[1,2,3,4],0)

def speeds_table(g,stage,x,actual=None):
    k=category(x)
    v=np.hypot(x[:,10],x[:,11])
    proj=(x[:,10:12]*x[:,5:7]).sum(1)
    if actual is None:
        actual=np.copysign(np.hypot(x[:,7],x[:,8]),(x[:,7:9]*x[:,5:7]).sum(1))
    signed=np.copysign(v,proj)
    metrics=dict(ref_mps=v,native_signed=actual,error_signed=actual-signed,error_abs_speed=abs(actual)-v,
                 vector_error=np.hypot(x[:,10]-x[:,7],x[:,11]-x[:,8]),
                 difference_ref_vs_backward=np.hypot(x[:,10]-x[:,12],x[:,11]-x[:,13]),
                 backward_mps=np.hypot(x[:,12],x[:,13]))
    for c,name in enumerate(cats):
        mask=k==c
        for metric,values in metrics.items():describe(values[mask],g,stage,name,metric)

def check(g):
    with np.load(OUT/f'fixed_{g}.npz') as f:
        x={k:f[k] for k in f.files if k!='z'}
    sc=x['scenario_id'];tr=x['track_id'];t=x['tick'];i=t==0
    v,start,first,kind,clean=inputs.complete_indices(t,x['event'],x['goal'],x['limit'],[tr,sc])
    end=np.r_[start[1:]-1,len(sc)-1]
    arch=inputs.cars(g,300000).loc[list(zip(sc[i],tr[i]))]
    assert np.array_equal(arch.map_id,x['map_id'][i])
    assert np.allclose(arch.start_goal_distance,x['initial'][i],atol=1e-5)
    dest=np.where(kind>0,'incident',np.where(x['goal'][end],'safe','timeout'))
    old=np.where(arch.incident,'incident',np.where(arch.safe_success,'safe','timeout'))
    new_first=np.where(kind,first,-1)
    a=pd.DataFrame(dict(group=g,scenario_id=sc[i],track_id=tr[i],archive=old,cpu=dest,archive_t=arch.first_incident_tick.to_numpy(),
        cpu_t=new_first,archive_length=arch.episode_length.to_numpy(),cpu_length=t[end]+1))
    rec=dict(group=g,step=300000,source='fixed_archive_vs_cpu',scenes=256,cars=len(a),frames=len(t),
        incident=int((kind>0).sum()),old_incident=arch.incident.sum(),first_diff=(a.cpu_t!=a.archive_t).sum(),
        outcome_diff=(dest!=old).sum(),length_diff=(a.archive_length!=a.cpu_length).sum(),clean=int(clean.sum()),
        long_cars=int((x['initial'][i]>=100).sum()),fields='原归档逐车结局和首事故时刻，CPU 完整首生状态编码、邻车与原生接触、DDR',
        missing='归档缺完整观测')
    path=inputs.folder(g,300000)/'readout_frames.npz'
    if path.exists():
        with np.load(path) as b:
            ix=pd.MultiIndex.from_arrays([b[k] for k in ('scenario_id','track_id','tick')])
            js=ix.get_indexer(pd.MultiIndex.from_arrays([sc,tr,t]))
            common=js>=0
            diff=np.full(len(sc),np.nan)
            diff[common]=np.abs(b['action'][js[common]]-x['action'][common]).max(1)
            a['action0_absmax']=diff[i]
            a['common']=np.add.reduceat(common.astype(int),start)
            a['max_action_error']=np.fmax.reduceat(diff,start)
            rec.update(shared_frames=common.sum(),archive_frames=len(ix),action_gt1e_5=(diff>1e-5).sum(),
                a0_gt1e_5=(diff[i]>1e-5).sum(),action_p95=np.nanquantile(diff,.95),action_absmax=np.nanmax(diff),
                event_diff=(b['event'][js[common]]!=x['event'][common]).sum())
    else:rec.update(missing='归档缺全程观测和动作')
    rows.append(rec);cars.append(a)
    print(rec,flush=True)
    if g=="R1":return
    l=pd.Index(x['entity_maps']).get_indexer(x['map_id'])
    e=x['entities']
    assert l.min()>=0
    for off,phase in ((0,'pre'),(18,'post')):
        full=e[...,off:off+18]
        valid=full[full[...,0]>0]
        replay=valid[valid[:,0]==3]
        speeds_table(g,phase,valid)
        audit.append(dict(group=g,phase=phase,scene_entity_ticks=len(valid),controlled=(valid[:,0]==1).sum(),
            static=(valid[:,0]==2).sum(),replay=len(replay),invalid=(replay[:,14]==1).sum(),jump=(replay[:,14]==3).sum(),
            initial=(replay[:,16]==0).sum(),initial_valid=((replay[:,16]==0)&(replay[:,9]>0)).sum(),
            no_history=(replay[:,14]==2).sum(),fallback=(replay[:,14]==4).sum(),
            ref_missing=(~np.isfinite(replay[:,10])).sum(),moving=(category(replay)==3).sum(),
            goal=x['goal'].sum(),zero_after_goal=x['arrival_zeroed'].sum(),
            recomputed_exact=len(t),front_binding=np.nan if off==0 else int((full[l,t,x['orig_lead_id'].astype(int),17].astype(bool)&(x['orig_lead_id']>=0)).sum()),
            ttc_binding=np.nan if off==0 else int((full[l,t,x['orig_ttc_id'].astype(int),17].astype(bool)&(x['orig_ttc_id']>=0)).sum())))
    n,s=np.nonzero(x['partners']>=0)
    j=x['partners'][n,s]
    speeds_table(g,'slot',e[l[n],t[n],j,:18],x['obs_speed'][n,s])
    n,j=np.nonzero(x['traffic']>0)
    speeds_table(g,'ddr',e[l[n],t[n],j,18:])
    collisions=np.minimum.reduceat(np.where(x['event']==1,t,999),start)
    for n,j in zip(*np.nonzero(x['contact'])):
        if t[n]!=collisions[v[n]]:continue
        p=e[l[n],t[n],j,18:]
        f=dict(group=g,scenario_id=sc[n],track_id=tr[n],tick=t[n],first_incident=clean[n],
               native_first=x['contact'][n,j]==2,object_id=int(p[1]),type=int(p[2]),kind=cats[int(category(p))],
               contact_zero=bool(p[17]),actual=np.hypot(p[7],p[8]),reference=np.hypot(p[10],p[11]))
        for h in [1,10,20]:
            q=np.arange(max(start[v[n]],n-h+1),n+1)
            match=(x['partners'][q]==j).any(1)
            hst=e[l[n],t[q],j,:18]
            same=(hst[:,1]==p[1])&(hst[:,15]==p[15])
            f[f'seen{h}']=int((same&match).sum())
            f[f'zero{h}']=int((same&match&(hst[:,17]>0)).sum())
        links.append(f)
for g in ('D1','B1','R1'):
    check(g)
    rows.extend([dict(group=g,step=300000,source='training_logs',fields='每 2K 原训练梯度与乘子，共 150 点',missing='缺历史批次、状态、噪声及逐动作导数'),
        *[dict(group=g,step=step,source='snapshot',fields='CPU mmap 权重、Replay、PID、Adam，32 个代理批次',
          missing='不能还原历史批次'+('，无 H3' if g=='R1' else '')) for step in ([100000,200000,300000] if g=='D1' else [300000])]])
for g in ['D2','B2','D3','B3']:
    rows.append(dict(group=g,step=300000,source='NA',missing='启动时未完成对应终点'))
if (OUT/'m3_coverage.csv').exists():
    for r in pd.read_csv(OUT/'m3_coverage.csv').itertuples():
        rows.append(dict(group='D1',step=300000,source='M3_'+r.split,scenes=r.scenarios,cars=r.vehicles,frames=r.frames,incident=r.all_incidents,clean=r.clean_frames,fields='独立默认策略 CPU 首生采集，按原始场景隔离，运动窗口标签',missing='冻结主体可能见过这些地图'))
for path,d in [('coverage',pd.DataFrame(rows)),('archive_cars',pd.concat(cars)),('m1_velocity',pd.DataFrame(speeds)),
               ('m1_object_links',pd.DataFrame(links)),('m1_validity',pd.DataFrame(audit))]:
    d.to_csv(OUT/(path+'.csv'),index=False,na_rep='NA',float_format='%.10g')
