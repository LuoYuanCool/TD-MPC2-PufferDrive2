"""Use exact next-cycle statistics and next three distinct frozen evaluations; never count repeat replays as independent."""
from panel21 import *
def cohorts(end,which):
 weak=get(out/'past.json')['weak'];known=set(get(out/'past.json')['past_success'])
 summary={};table=[];step=[];updates=[];taught=[];comparison={}
 def weakrow(a,k):
    d=out/'weak'/('D20' if k==100000 else a)
    p=d/f'{k}.csv'
    assert digest(p)==get(p.with_suffix('.json'))['csv']
    return {int(r['map_id']):int(r['y']) for r in read(p)}
 for a in which:
    side=R.parent/'pilot_20/bulk/D/pairs' if a=='D20' else R/'bulk'/a/'pairs'
    info={k:get(side/f'{k}.json') for k in range(100000,end,1000)}
    steps=sum(v['steps']+1000 for v in info.values())
    width=10000 if a=='D20' else 5000
    data={k:weakrow(a,k) for k in range(100000,end+1,width)}
    for grid in sorted({10000,width}):
      nodes=list(range(100000,end+1,grid))
      y=np.array([[data[k][m] for k in nodes] for m in weak]);ok=y==0
      stable=np.array([ok[:,i:i+3].all(1) for i in range(1,len(nodes)-2)]).T if len(nodes)>3 else np.zeros((len(y),1),bool)
      learned=(~ok[:,0])&stable.any(1);loss=ok[:,0]&(~ok[:,1:]).any(1)
      knew=np.array([i in known for i in weak])
      if grid==10000:comparison[a]=np.stack([learned,loss],1)
      for i,k in enumerate(nodes):
        if i==0:continue
        step.append(dict(a=a,spacing=grid,k=k,**vals(y[:,i]),gain=((~ok[:,i-1])&ok[:,i]).sum(),loss=(ok[:,i-1]&~ok[:,i]).sum()))
      table.append(dict(a=a,spacing=grid,sim=steps,n=len(weak),base=(ok[:,0]).sum(),at_end=ok[:,-1].sum(),acquired=learned.sum(),from_never=(learned&~knew).sum(),
          recovered=(learned&knew).sum(),lost=loss.sum(),per_million=learned.sum()*1e6/steps,lost_per_million=loss.sum()*1e6/steps,
          first_seen=((~knew)&(~ok[:,0])&ok[:,1:].any(1)).sum(),regressed_after_learning=(learned&~ok[:,-1]).sum(),
          retained=(ok.all(1)).sum(),first_possible=grid*3+100000))
    follow={t['sid']:t for v in info.values() for t in v['assisted']}
    bridge={t['id']:t for v in info.values() for t in v.get('follow',[])}
    trials=[];prior=set(known);reopened=set()
    for k,rec in info.items():
        tr=get(side/f'{k}.trace.json')
        assert sum(t['T'] for t in tr)==rec['steps'] and len(tr)==rec['runs']
        passed={t['m'] for t in tr if t['how']=='auto' and t['y']==0}
        for p in rec['pairs']:
            if p['side']!='rescue':continue
            m=p['m'];sid=p['id']
            f=follow.get(sid,{})
            assert bool(f)==(k+1000<end)
            b=rec.get('bridges',{}).get(sid)
            r=bridge.get(sid,{})
            if a=='D' and f:assert r['auto']==f['autonomous']
            row=dict(a=a,k=k,m=m,sid=sid,source=p['source'],known_before=int(m in prior),previously_selected=int(m in reopened),original=p['j'],
               frames=b['r']-b['l'] if b else p['j'],entry_only=b['first'] if b else None,autonomous=f.get('autonomous'),less=f.get('y'),
               previous=r.get('old'),minus_first=r.get('minus_first'),minus_last=r.get('minus_last'))
            reopened.add(m)
            for i in sorted({width,10000}):
              after=[data[t][m] for t in data if t>k and t%i==0][:3]
              row['timeline'+str(i)]=','.join(map(str,after))
              row['three'+str(i)]=int(after==[0,0,0])
            trials.append(row)
        prior|=passed
    taught+=trials
    for label,rows in [('all',trials),('not_seen',[x for x in trials if not x['known_before']]),('seen',[x for x in trials if x['known_before']]),('short',[x for x in trials if x['frames']==1]),('long',[x for x in trials if x['frames']>1])]:
        if not rows:continue
        seq=[r['frames'] for r in rows]
        summary[a+'_'+label]=dict(n=len(rows),maps=len({x['m'] for x in rows}),old=int(sum(x['source']=='old' for x in rows)),mean=np.mean(seq),
          distribution=np.percentile(seq,[0,25,50,75,100]).tolist(),original_med=np.median([x['original'] for x in rows]),
          shortened=sum(r['frames']<r['original'] for r in rows),
          next_available=sum(r['autonomous'] is not None for r in rows),next_ok=sum(r['autonomous']==0 for r in rows),next_unique=len({r['m'] for r in rows if r['autonomous']==0}),
          first_ok=sum(r['entry_only']==0 for r in rows),next_assisted=sum(r['previous']==0 for r in rows),drop_first=sum(r['minus_first']==0 for r in rows),drop_last=sum(r['minus_last']==0 for r in rows),
          common_observed=sum(r['timeline10000'].count(',')==2 for r in rows),common_three=sum(r['three10000'] for r in rows),common_distinct=len({r['m'] for r in rows if r['three10000']}),
          common_chain=len({r['m'] for r in rows if r['three10000'] and r['autonomous']==0}),
          denser_distinct=len({r['m'] for r in rows if r.get('three5000')}) if width==5000 else None)
    for k,rec in info.items():
        datafile=get(base(a)/'data'/f'{k}.json')
        q=datafile['audit'];j=datafile['rows'];checks=[r for r in j if r.get('joint' if a=='D' else 'keep_n')]
        for side_name in ['rescue','break']:
            pairs=[v for v in rec['pairs'] if v['side']==side_name]
            updates.append(dict(a=a,k=k,side=side_name,offers=len(rec['proposals']) if side_name=='rescue' and 'proposals'in rec else None,
               verified=len(pairs),used=len({i['id'] for i in pairs if q['reuse'].get(i['id'])}),presentations=sum(q['reuse'].get(i['id'],0) for i in pairs),
               max_uses=max(q['reuse'].get(i['id'],0) for i in pairs),nonempty=sum(bool(t.get('guards' if a=='D' else 'directed')) for t in checks),
               checks=len(checks),impact=min(q['impact'])))
 for r in taught:r.setdefault('timeline5000','');r.setdefault('three5000',None)
 for tag,v in [('acquisition',table),('weak_nodes',step),('taught',taught),('use',updates)]:write(out/f'{tag}_{end}.csv',v)
 if 'D' in comparison:
    for ref in set(which)-{'D'}:
       summary['D-'+ref]=[ci((x.astype(float)-y)*len(weak)) for x,y in zip(comparison['D'].T,comparison[ref].T)]
 dump(f'withdraw_{end}.json',summary)
 print('WEAK',table)
 print('HANDOFF',{k:v for k,v in summary.items() if k.endswith('_all')})
if __name__=='__main__':cohorts(int(sys.argv[1]),sys.argv[2:] or arms)
