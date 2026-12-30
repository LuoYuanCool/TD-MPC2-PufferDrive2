"""Secondary first-second and paired behavior checks. No network required."""
from behavior_stats import *
def summary(z):
    counts=np.bincount(z.y,minlength=4)
    gain=(z.y==0).astype(int)-(z.old==0).astype(int)
    risk=z.y.isin([1,2]).astype(int)-z.old.isin([1,2]).astype(int)
    assert len(z)==z.map_id.nunique()
    lo,hi=ci(np.stack([gain,risk],1))
    return dict(n=len(z),safe=counts[0],collision=counts[1],off=counts[2],timeout=counts[3],
        early=z.early.sum(),gained=(gain>0).sum(),lost=(gain<0).sum(),net=gain.sum(),
        pp=gain.mean()*100,lo=lo[0],hi=hi[0],acc_pp=risk.mean()*100,acc_lo=lo[1],acc_hi=hi[1])
def secondary():
    tab=[]
    for path in (OUT/'axis').glob('*.csv'):
        v=read(path)
        hand=read(OUT/'handoff'/(path.stem+'.csv'))
        ref=v[v.arm=='both'].set_index('map_id')
        for a,b in v.groupby('arm'):
            if a in ['both','mean']:
                k='G' if a=='both' else 'Gmean'
                br=hand[(hand.arm==k)&(hand.h==10)].set_index('map_id').loc[b.map_id]
                assert np.array_equal(br.y,b.y) and abs(br.end.to_numpy()-b.end).max()<=1
            for sub,x in [('all',b),('fit',b[b.source!='C275']),('C275',b[b.source=='C275'])]:
                tab.append(dict(model=path.stem,arm=a,subset=sub,ref='A',**summary(x)))
                if a in ['reverse','mean']:
                    q=x.assign(old=ref.loc[x.map_id,'y'].to_numpy())
                    tab.append(dict(model=path.stem,arm=a,subset=sub,ref='both',**summary(q)))
                    tab.append(dict(model=path.stem,arm=a,subset=sub+'_full_input',ref='both',**summary(q[q.early==0])))
    pd.DataFrame(tab).to_csv(OUT/'axis_results.csv',index=False)
def patterns():
    refs=read(OUT/'handoff/refs.csv')
    with np.load(OUT/'handoff/refs.npz') as f:
        tapes=f['a'];rt=f['trajectory']
    index={r.map_id:j for j,r in enumerate(refs.itertuples())}
    tab=[]
    for path in (OUT/'womd').glob('*.csv'):
        base=read(path)
        w=np.load(path.with_suffix('.npz'))
        a,z=w['a'],w['state']
        for i,r in base[base.arm=='A'].iterrows():
            n=int(r.end)
            p=a[i,:n]
            row={k:r[k] for k in ['model','group','map_id','scenario_id','track_id','y','end']}
            for j,name in enumerate(['a','s']):
                x=p[:,j]
                diff=np.diff(x)
                u=x[np.abs(x)>.05]
                row.update({name+'_'+k:v for k,v in dict(abs=np.abs(x).mean(),sat=(np.abs(x)>.95).mean(),
                    local=(1-x*x).mean(),variation=np.abs(diff).sum()/max(n-1,1),change=(np.abs(diff)>.1).sum()/max(n-1,1),
                    reversal=(u[1:]*u[:-1]<0).sum(),fall=(np.diff(np.abs(x))<-.25).sum(),
                    start=x[0],first10=np.abs(x[:10]).mean()).items()})
            row.update(co_change=((np.abs(np.diff(p,axis=0))>.1).all(1)).sum()/max(n-1,1),
                       braking_turn=((p[:,0]<-.5)&(np.abs(p[:,1])>.5)).mean())
            if r.map_id in index:
                q=index[r.map_id]
                end=refs.iloc[q].end
                actions=tapes[q]
                length=min(n,end)
                turn=np.abs(np.diff(np.unwrap(np.r_[rt[q,0,2],rt[q,:end,10]]))).cumsum()
                def phase(k):
                    if k<0:return 'none'
                    if k>end:return 'past_ref'
                    if np.degrees(turn[-1])<10:return 'low_yaw'
                    f=turn[k-1]/turn[-1]
                    return 'entry' if f<.1 else 'turn' if f<.9 else 'exit'
                gap=np.linalg.norm(z[i,1:length+1,:2]-rt[q,:length,8:10],axis=1)
                first=int(np.argmax(gap>=1)+1) if gap.max()>=1 else -1
                row.update(ref=refs.iloc[q].source,initial_ref_a=actions[0,0],initial_ref_s=actions[0,1],
                  end_phase=phase(n),first_gap=first,gap_phase=phase(first),ref_end=end,
                  gap_at10=gap[9] if length>=10 else np.nan,reentry=int(first>0 and (gap[first:]<1).any()))
            tab.append(row)
    d=pd.DataFrame(tab)
    d.to_csv(OUT/'action_patterns.csv',index=False)
    q=d.groupby(['model','group',d.y.eq(0).rename('safe')])
    q[['a_abs','s_abs','a_sat','s_sat','a_local','s_local','a_variation','s_variation','a_change','s_change','a_reversal','s_reversal','a_fall','s_fall','co_change','braking_turn']].mean().assign(n=q.size()).to_csv(OUT/'patterns_by_group.csv')
def pools():
    tab=[]
    for env in ('womd','self','holdout'):
        rows=[]
        for path in (OUT/env).glob('*.csv'):
            k=issue(read(path))
            if env!='holdout':k=k[k.group=='turn']
            k=k[(k.t==0)&(k.arm.isin(['B','C','D','Es150','Fs150']))]
            rows.append(k)
            if path.stem.startswith('I'):continue
            if env=='holdout':
                for (h,arm),q in k.groupby(['h','arm']):
                    tab.append(dict(env=env,model='D300_full',arm=arm,h=h,**tr(q)))
        if env!='womd':continue
        d=pd.concat(rows)
        for (h,arm),v in d[d.model.str.startswith('I')].groupby(['h','arm']):
            if v.model.nunique()!=3:continue
            z=v.groupby(KEY)[['gain','risk']].mean()
            assert len(z)==160
            lo,hi=ci(z)
            tab.append(dict(env=env,model='I_mean',arm=arm,h=h,n=len(z),safe=v.safe.sum()/3,
                       rescue=(v.gain>0).sum()/3,loss=(v.gain<0).sum()/3,net=z.gain.sum(),pp=100*z.gain.mean(),
                       low=lo[0],high=hi[0],acc_pp=100*z.risk.mean(),acc_low=lo[1],acc_high=hi[1]))
    pd.DataFrame(tab).to_csv(OUT/'pooled.csv',index=False)
if __name__=='__main__':
    secondary()
    patterns()
    pools()
