"""Pooled descriptive summaries, per-source timing and closed-loop execution diagnostics."""
from stats02 import *
from report02 import md,save,view
def pooled():
    # No resampling across cohorts, no counting duplicate baseline cells twice.
    values=pd.concat([pd.read_csv(OUT/(k+'_metrics.csv')) for k in ('frozen','final')]).drop_duplicates(['cohort','label','population'])
    out=[]
    for (label,pop),t in values.groupby(['label','population']):
        if len(t)!=3:continue
        n=t.n.sum()
        x=dict(label=label,population=pop,n=n,km=t.km.sum(),events_per_km=t.segments.sum()/t.km.sum(),speed=(t.speed*t.n).sum()/n)
        for k in METRICS[:8]:
            x[k+'_n']=t[k+'_n'].sum()
            x[k]=100*x[k+'_n']/n
        out.append(x)
    df=pd.DataFrame(out)
    df.to_csv(OUT/'pooled_descriptive.csv',index=False)
    pairs=pd.concat([pd.read_csv(OUT/(k+'_transitions.csv')) for k in ('frozen','final')]).drop_duplicates(['cohort','label','population'])
    pairs=pairs[pairs.groupby(['label','population']).n.transform('count')==3]
    flow=pairs.groupby(['label','population']).sum(numeric_only=True).reset_index()
    flow.to_csv(OUT/'pooled_flows.csv',index=False)
    return df,flow
def intermediate(end):
    out=[]
    for u in range(310000,end+1,10000):
        for k in ('T0','T1'):
            q,m,_=cell((k,u,'A','all'),'fixed')
            out.append([k,u,len(q),q.safe.sum(),q.incident.sum(),q.dnf.sum(),q.first_off.sum(),
                        int(q[q.start_goal_distance>=100].safe.sum()),round(q.speed.mean(),3),round(q.segments.sum()/q.km.sum(),3),
                        round(m['scale'],6),round(m['seconds'],1)])
    tab=pd.DataFrame(out,columns=['分支','更新','车辆','无事故到达','事故','净超时','首出界','长途到达','均速','事故段/km','尺度','评估秒'])
    tab.to_csv(OUT/'new_nodes.csv',index=False)
    return md(tab.columns,tab.itertuples(index=False,name=None))
def timing():
    stats=[]; marks=[]
    for v in ('T0','T1'):
        folder=ROOT/v/'logs'
        rows=[json.loads(line) for line in open(folder/'collection.jsonl')]
        assert all(r['first_update']==300001+i*16 for i,r in enumerate(rows))
        selected=[r['calls'] for r in rows if r['calls'] is not None]
        t=pd.DataFrame([x['timing'] for x in selected])
        if not t.empty:
            for tag,lo,hi in [('all',1,10000),('1-8',1,8),('9-16',9,16),('17-32',17,32),('33+',33,10000)]:
                f=t[t.n.between(lo,hi)]
                if f.empty:continue
                stats.append(dict(group=v,batch=tag,calls=len(f),frames=f.n.sum(),model_median=f.model_ms.median(),model_p95=f.model_ms.quantile(.95),
                        wall_median=f.wall_ms.median(),wall_p95=f.wall_ms.quantile(.95),frames_per_second=1000*f.n.sum()/f.wall_ms.sum(),
                        candidate_transitions=384*f.n.sum(),rescore_transitions=9*f.n.sum(),actual_transitions=f.computed_rows.sum()*393,
                        actual_tail=f.computed_rows.sum()*131))
        for line in open(folder/'optimizer.jsonl'):
            r=json.loads(line)
            for k,z in r.get('groups',{}).items():
                marks.append(dict(group=v,at=r['step'],parameters=k,**z))
    pd.DataFrame(stats).to_csv(OUT/'training_planning_time.csv',index=False)
    pd.DataFrame(marks).to_csv(OUT/'optimizer_groups.csv',index=False)
def statuses(d,t,labels):
    p=view(d,'all').set_index('label')
    lines=[]
    for label in labels:
        new,old=label.split('-')
        v=view(t,'all',[label]).iloc[0]
        x,y=p.loc[new],p.loc[old]
        net=lambda k:int(x[k+'_n']-y[k+'_n'])
        assert v.rescued-v.lost==net('safe')
        lines.append([label,v.rescued,v.lost,*['%+d'%net(k) for k in ('safe','incident','dnf','first_off','collision')]])
    return md(['合并差值','救回','损失','无事故到达','事故','净超时','首出界','曾碰撞'],lines)
