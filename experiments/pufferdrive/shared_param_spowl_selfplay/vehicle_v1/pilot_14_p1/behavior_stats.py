"""Each planned treatment contributes exactly one record per eligible map."""
from pathlib import Path
from functools import lru_cache
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'out'
KEY=['map_id','scenario_id','track_id']
def read(p):
    return pd.read_csv(p,dtype={'scenario_id':str})
history=read(ROOT/'history_dev.csv')
def issue(df):
    aa=df[df.arm=='A'][KEY+['y','end','group']].rename(columns={'y':'old','end':'before'})
    assert not aa.duplicated(KEY).any()
    x=df.merge(aa,on=KEY+['group'],validate='many_to_one')
    assert len(x)==len(df) and not df.duplicated(KEY+['arm','h','t']).any()
    x['safe']=(x.y==0).astype(int)
    x['gain']=x.safe-(x.old==0).astype(int)
    x['acc']=x.y.isin((1,2)).astype(int)
    x['risk']=x.acc-x.old.isin((1,2)).astype(int)
    return x
@lru_cache(maxsize=12)
def weights(n):
    return np.random.default_rng(14103).multinomial(n,[1/n]*n,5000)/n
def ci(x):
    v=np.asarray(x,dtype=float)
    return np.quantile(weights(len(v))@v*100,[.025,.975],axis=0)
def tr(v):
    old=v.old.to_numpy();y=v.y.to_numpy()
    n=len(y)
    assert v.map_id.nunique()==n
    lo,hi=ci(v[['gain','risk']])
    kept=(old==0)&(y==0)
    reached=v.end[y==0]
    common=(v.end-v.before)[kept]
    return dict(n=n,A=int(sum(old==0)),safe=int(sum(y==0)),col=int(sum(y==1)),off=int(sum(y==2)),timeout=int(sum(y==3)),
        pct=100*(y==0).mean(),col_pct=100*(y==1).mean(),off_pct=100*(y==2).mean(),to_pct=100*(y==3).mean(),
        keep=int(sum(kept)),rescue=int(sum(v.gain>0)),loss=int(sum(v.gain<0)),net=int(v.gain.sum()),
        pp=v.gain.mean()*100,low=lo[0],high=hi[0],acc_net=int(v.risk.sum()),acc_pp=100*v.risk.mean(),acc_low=lo[1],acc_high=hi[1],
        arrive=reached.mean()/10,delta_time=common.mean()/10,changed=v.changed.sum(),early=v.early.sum(),
        a_zero=(v.a0.abs()<.05).sum(),s_zero=(v.s0.abs()<.05).sum(),a_sat=(v.a0.abs()>.95).sum(),s_sat=(v.s0.abs()>.95).sum(),
        a_clip=(v.clip_a>0).sum(),s_clip=(v.clip_s>0).sum(),**{f'n{i}{j}':int(sum((old==i)&(y==j))) for i in range(4) for j in range(4)})
def effects(v):
    # Same eligible identities for every term, linear interactions are descriptive.
    vals={(t,h,a):q.set_index('map_id') for (t,h,a),q in v.groupby(['t','h','arm'])}
    res=[]
    def contrast(label,terms):
        if any(k not in vals for k in terms):return
        m=next(iter(vals[k].index for k in terms))
        for k in terms:m=m.intersection(vals[k].index)
        x=sum(c*vals[k].loc[m,['gain','risk']].to_numpy() for k,c in terms.items())
        lo,hi=ci(x)
        res.append(dict(comp=label,n=len(x),net=x.sum(0)[0],pp=x.mean(0)[0]*100,low=lo[0],high=hi[0],acc_pp=x.mean(0)[1]*100,acc_low=lo[1],acc_high=hi[1]))
    for h in (3,6,10):
        contrast(f'B-C-D+A_{h}',{(0,h,'B'):1,(0,h,'C'):-1,(0,h,'D'):-1})
        contrast(f'D-C_{h}',{(0,h,'D'):1,(0,h,'C'):-1})
    for arm in 'BCD':
        for h in (6,10):contrast(f'{arm}_{h}-3',{(0,h,arm):1,(0,3,arm):-1})
        for t in (10,20,40):contrast(f'{arm}6_t{t}-0',{(t,6,arm):1,(0,6,arm):-1})
    for x,arm in zip('asb','CDB'):
        contrast(f'equal_{x}',{(0,6,'F'+x+'50'):1,(0,3,arm):-1})
        for k in ('50','150'):
            contrast(f'F-E-{arm}+A_{x}{k}',{(0,6,'F'+x+k):1,(0,6,'E'+x+k):-1,(0,6,arm):-1})
            contrast(f'scale_duration_{x}{k}',{(0,6,'F'+x+k):1,(0,3,'F'+x+k):-1,(0,6,arm):-1,(0,3,arm):1})
    return res
def paired_inputs(d,path):
    out=[]
    arrays=np.load(path.with_suffix('.npz'))
    state=arrays['state']
    for x,arm,axes in [('s','D',[1]),('a','C',[0]),('b','B',[0,1])]:
        a=d[(d.t==0)&(d.h==3)&(d.arm==arm)]
        b=d[(d.t==0)&(d.h==6)&(d.arm=='F'+x+'50')]
        if b.empty:continue
        assert a.map_id.tolist()==b.map_id.tolist()
        ok=(a.executed.to_numpy()==3)&(b.executed.to_numpy()==6)
        aa,bb=arrays['a'][a.index,:3],arrays['a'][b.index,:6]
        diff=np.max(np.abs(aa.sum(1)[:,axes]-bb.sum(1)[:,axes]),axis=1)
        assert np.all(diff[ok]<1e-6)
        for i,j,k,dd in zip(a.index,b.index,ok,diff):
            l,r=d.loc[i],d.loc[j]
            row=dict(model=l.model,map_id=l.map_id,group=l.group,axis=x,complete=k,error=dd,
                     y3=l.y,y6=r.y,dv3=l.dv,dv6=r.dv,yaw3=l.yaw,yaw6=r.yaw,move3=l.displacement,move6=r.displacement)
            if k and min(l.end,r.end)>=6:
                z=state[[i,j],6]
                row.update(position_gap6=np.linalg.norm(z[0,:2]-z[1,:2]),
                    heading_gap6=abs(np.degrees(np.angle(np.exp(1j*(z[0,4]-z[1,4]))))),
                    speed_gap6=abs(np.diff(np.linalg.norm(z[:,2:4],axis=1))[0]))
            out.append(row)
    return out
def main():
    table=[];inter=[];dose=[];subset=[];upper=[];strata=[]
    for env in ('womd','holdout','self'):
        for path in sorted((OUT/env).glob('*.csv')):
            d=read(path)
            x=issue(d)
            name=path.stem
            if env=='womd':
                chk=x[x.arm=='A'].merge(history,on=KEY,validate='1:1')
                assert len(chk)==768 and np.array_equal(chk.y,chk[name if name!='P350' else 'A'])
                dose+=paired_inputs(d,path)
            for g,b in x.groupby('group'):
                fields=dict(env=env,model=name,group=g)
                for (t,h,a),v in b.groupby(['t','h','arm']):
                    table.append(dict(**fields,t=t,h=h,arm=a,**tr(v)))
                inter.extend(dict(**fields,**r) for r in effects(b))
                if g!='turn' or env!='womd':continue
                sub=b.merge(history.drop(columns='group'),on=KEY,validate='many_to_one')
                for s in ('p0_common_fail','I_all_fail','D_fail_I_all_safe','D_safe_I_all_fail','old_safe_I_all_fail','stable7'):
                    f=sub[sub[s]&(sub.t==0)&sub.arm.isin(['B','C','D','Es150','Fs150','A'])]
                    for (h,a),v in f.groupby(['h','arm']):
                        subset.append(dict(model=name,subset=s,h=h,arm=a,**tr(v)))
                for arm in ['B','C','D','Es150','Fs150','Es-100','Ea-100','Es50','Fs50']:
                    v=b[(b.t==0)&(b.arm==arm)&(b.h==6)]
                    for tag,z in v.groupby(pd.cut(v.s0.abs(),[-1,.05,.25,.5,.95,1],include_lowest=True),observed=True):
                        strata.append(dict(model=name,arm=arm,abs_steer=str(tag),**tr(z)))
                for category,zz in [('hold',b[b.arm.isin(list('BCD'))]),('amp',b[b.arm.str.startswith(('E','F'))]),('all_local',b[~b.arm.isin(['A','freq'])])]:
                    for i,v in zz.groupby('map_id'):
                        upper.append(dict(model=name,category=category,map_id=i,old=v.old.iloc[0],count=len(v),anysafe=int(v.safe.any()),anyloss=int((v.gain<0).any())))
    for name,tab in [('behavior',table),('interactions',inter),('dose',dose),('subsets',subset),('opportunities',upper),('strata',strata)]:
        pd.DataFrame(tab).to_csv(OUT/(name+'.csv'),index=False,float_format='%.7g')
if __name__=='__main__':main()
