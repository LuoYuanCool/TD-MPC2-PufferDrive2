from panel21 import *
def channels(end):
 ledger=[];decades=[];seen=set();allj=[];aux=[];stats=[];reuse=[];early=set(get(out/'past.json')['past_success'])
 for k in range(100000,end,1000):
    d=get(R/f'D/data/{k}.json')
    info=get((R/d['packet']).with_suffix('.json'))
    checked=[r for r in d['rows'] if r.get('joint')]
    allj+=checked
    gg={p['m']:p for p in info['guards']}
    rows=[]
    for g in gg.values():
        reuse.append(dict(k=k,m=g['m'],source=g['source'],from_past=int(g['m'] in early),previous_direction=int(g['m'] in seen),
           uses=sum(g['m'] in r['guard_ids'] for r in checked),y=g['y'],at=g['t']))
        seen.add(g['m'])
    for r in checked:
        a=np.array(r['actions'])
        h=r['entries']
        u=r['step']
        y=dict(k=k,step=u,entry=h,mid=r.get('mid'),autonomous=r.get('independent'),guards=r['guards'],invalid=sum(r['invalid_axes']),post_move=r['action_change'],readout=r['readout_change'],
               closer=int(r.get('closer',False)),cause=r['cause'],actor_before=np.linalg.norm(a[0]-a[1]),actor_adam=np.linalg.norm(a[1]-a[2]),actor_total=np.linalg.norm(a[-1]-a[0]),
               residual0=r['pre_residual'],residual1=r['post_residual'],off_effect=r['protection_effect'],relief=r['relief'],corrected=r['accepted'],
               violations=r['old_violations'],protected=r['protect_effective'],protected_action=r['protect_action'],distance0=r.get('distance0'),distance1=r.get('distance1'),
               hidden=r.get('rescue_effect'),hidden_action=r.get('hidden_action_diff'),axis_cos=r.get('axis_cos'),back_drift=r['guard_drift'],saturated=r.get('saturated'),
               wm_entry=np.linalg.norm(a[0,0]-a[1,0]) if h else None,adam_entry=np.linalg.norm(a[1,0]-a[2,0]) if h else None,joint_entry=np.linalg.norm(a[2,0]-a[-1,0]) if h else None)
        rows.append(y)
    ledger+=rows
    extra=info['credits']
    stats.append(dict(k=k,guard=len(gg),search=info['cover']['checked'],counter=info['cover']['fail'],fallback=info.get('guard_supplement',0),
                     extra=info['extra'],other=sum(1 for v in info['proposals'] if v['source']!='old'),directions=sum(r['guards']>0 for r in checked),
                     hidden=sum(r.get('rescue_effect',0)>0 for r in checked),toward=sum(r.get('closer',False) for r in checked),protect=sum(r['protect_effective'] for r in checked),
                     **{x:extra.get(x,0) for x in ['entry','previous','recheck','protect_requests'] if x!='protect_requests'},protect_requests=extra.get('protect',0)))
 ev={r['step']:r for r in lines(R/'D/data/events.jsonl') if r['step']<=end}
 for r in ledger:
    s=r['step']
    r['retained']=ev.get(s+1,{}).get('retained')
    assert (r['retained'] is not None)==r['corrected']
 for i in list(range(100000,end,10000))+[None]:
    j=[r for r in ledger if i is None or i<=r['k']<i+10000]
    gg=[r for r in reuse if i is None or i<=r['k']<i+10000]
    e=[r for r in j if r['entry']]
    h=[r for r in e if r['hidden']>0]
    c=[r for r in j if r['corrected']]
    p=[r for r in j if r['protected']]
    gp={r['m'] for r in gg}
    a=np.array([r['retained'] for r in c])
    keys={r['step']:r for r in allj}
    proto=lambda seq:len({g for r in seq for g in keys[r['step']]['guard_ids']})
    decades.append(dict(k=i or 'all',joint=len(j),entries=len(e),direct=sum(r['autonomous'] for r in e),hidden=len(h),hidden_maps=len({r['mid'] for r in h}),hidden_action=sum(r['hidden_action']>1e-8 for r in h),
      closer=sum(r['closer'] for r in e),closer_maps=len({r['mid'] for r in e if r['closer']}),corrected=len(c),first=c[0]['step'],med_move=np.median([r['readout'] for r in c]),
      guard_maps=len(gp),old=len(gp&early),new=len(gp-early),directed=sum(r['guards']>0 for r in j),
      violated=sum(r['violations']>0 for r in j),violations=sum(r['violations'] for r in j),protected=len(p),first_active=p[0]['step'] if p else None,
      directions_in_effective_batches=proto(p),protect_action=sum(r['protected_action']>1e-8 for r in p),relief_negative=sum(r['relief']< -1e-7 for r in j),
      increased=sum(r['residual1']>r['residual0']+1e-6 for r in j),
      retained=np.median(a),under_half=(a<.5).sum(),reversed=(a<=0).sum(),saturated=sum(bool(r['saturated']) for r in e),
      away=sum(r['distance1']>r['distance0']+1e-8 for r in e),unmoved=sum(not r['corrected'] for r in e),
      olderr=np.median([r['distance0'] for r in e]),newerr=np.median([r['distance1'] for r in e]),bg=np.median([r['back_drift'] for r in c])))
 for name,rows in [('joints',ledger),('guards',reuse),('channel_summary',decades),('collection',stats)]:
    if rows:write(out/f'{name}_{end}.csv',rows)
 print('CHANNELS',decades[-1])
if __name__=='__main__':channels(int(sys.argv[1]))
