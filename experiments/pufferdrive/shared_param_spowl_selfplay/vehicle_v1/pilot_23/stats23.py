"""Map-paired summaries only. No model loads. Also runs on the archived tables."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
P=Path('tables')
def tab(name):return pd.read_csv(P/(name+'.csv'),dtype={'scenario_id':str},keep_default_na=False)
def out(name,data):
    df=pd.DataFrame(data)
    df.to_csv(P/(name+'.csv'),index=False)
def bundle(a):
    n=len(a);return dict(n=n,maps=a.map_id.nunique(),success=int(a.success.sum()),collision=int((a.y==1).sum()),offroad=int((a.y==2).sum()),acc=int(a.acc.sum()),timeout=int(a.timeout.sum()),strict=int(a.strict.sum()),success_rate=a.success.mean(),acc_rate=a.acc.mean(),strict_rate=a.strict.mean(),cover=a.cover.mean(),changed=a.changed.mean(),penalty=a.cost.mean(),costsum=int(a.cost.sum()),effective=int(a.delivered.sum()))
def ci(x):
    x=np.asarray(x,dtype=float);n=len(x)
    rg=np.random.default_rng(20261224);pts=rg.integers(0,n,(10000,n))
    return [x.mean(),*np.quantile(x[pts].mean(1),[.025,.975])]
def paired(u,v,name,cond,a,b,rule):
    key=['map_id','test'];u=u.set_index(key).sort_index();v=v.set_index(key).sort_index()
    assert u.index.equals(v.index) and not u.index.duplicated().any()
    q=dict(stratum=name,condition=cond,contrast=a+'-'+b,rule=rule,maps=u.index.get_level_values(0).nunique(),n=len(u))
    for k in ['success','strict','acc','timeout','cost','changed','cover']:
        delta=u[k]-v[k];diff=delta.groupby(level=0).mean()
        q[k+'_sum']=int(delta.sum());q[k+'_mean'],q[k+'_lo'],q[k+'_hi']=ci(diff)
    q.update(gains=int(((u.y==0)&(v.y!=0)).sum()),losses=int(((u.y!=0)&(v.y==0)).sum()),both=int(((u.y==0)&(v.y==0)).sum()),paired_less=int(((u.y==0)&(v.y==0)&(u.changed<v.changed)&(u.cover<v.cover)).sum()),S_to_A=int(((v.y==0)&(u.acc==1)).sum()),A_to_T=int(((v.acc==1)&(u.y==3)).sum()))
    return q
def bucket(a):
    return pd.cut(a,[0,1,6,12,100],labels=['1','2-6','7-12','13+'])
def main():
    h=tab('heldout');ds=tab('bounds');s=tab('screen');w=tab('selected');q=tab('entry');z=tab('axis');ar=tab('after');demo=tab('demo');native=tab('native')
    ds['length']=bucket(ds.L)
    cross=pd.crosstab(ds.source,ds.length,dropna=False).reindex(['old','near','wide','explore'],fill_value=0)
    out('sources',cross.reset_index())
    focus=ds[ds.focus==1];k=focus.map_id
    masks={'all':k,'short':focus[focus.L<=6].map_id,'long':focus[focus.L>6].map_id,'7-12':focus[(focus.L>6)&(focus.L<=12)].map_id,'13+':focus[focus.L>12].map_id,'old':focus[focus.source=='old'].map_id,'never':focus[focus.layer.isin(['never','first'])].map_id,'true_first':focus[focus.different==1].map_id,'reached':q[(q.primary==1)&(q.reached==1)].map_id,'shrunk':focus[focus.fraction<1].map_id}
    masks.update({v:focus[focus.layer==v].map_id for v in ['regressed','switch','stable','recent']})
    scores=[];delta=[]
    for name,ids in masks.items():
        if len(ids)==0:continue
        g=h[h.map_id.isin(ids)]
        for test,ls in {'clean':['clean'],'mix':['mix'],'test':['long','steer','delay','tracking'],'longitudinal':['long'],'steering':['steer'],'delay':['delay'],'tracking':['tracking']}.items():
            a=g[g.test.isin(ls)]
            for (method,rule),b in a.groupby(['method','rule']):
                scores.append(dict(stratum=name,condition=test,method=method,rule=rule,**bundle(b)))
            if test not in ['clean','mix','test'] or name not in ['all','long','13+','short','true_first','reached','shrunk']:continue
            for i,j,rule in [('A1','A0','full'),('B1','B0','full'),('R','A0','full'),('R','A1','full'),('R','B1','full'),('C','B1','full')]+[('R','C',r) for r in ['full','frames','unique','elapsed']]:
                delta.append(paired(a[(a.method==i)&(a.rule==rule)],a[(a.method==j)&(a.rule==rule)],name,test,i,j,rule))
    out('score',scores);out('paired',delta)
    H=h[(h.rule=='full')&(h.focus==1)];test=H[~H.test.isin(['mix','clean'])]
    clean=H[H.test=='clean'];mix=H[H.test=='mix']
    ind=['map_id','scenario_id','track_id','L','source','layer']
    per=test.groupby(ind+['method'])[['success','strict','acc','timeout','cost','cover','changed']].mean().unstack('method')
    per.columns=['_'.join(c) for c in per.columns]
    per=per.reset_index().set_index('map_id')
    for method in ['A0','A1','B0','B1','C','R']:
        for nm,dat in [('clean',clean),('mix',mix)]:
            per[nm+'_'+method]=dat[dat.method==method].set_index('map_id').success
        per['robust_'+method]=((per['strict_'+method]>=.5)&(per['clean_'+method]==1)).astype(int)
    per['entry_reached']=q[q.primary==1].set_index('map_id').reached
    per['new_state']=q[q.primary==1].set_index('map_id').same.eq(0).astype(int)
    per['eligible']=per.index.isin(demo.map_id).astype(int)
    per['remaining_help']=demo.set_index('map_id').future
    per['off_y']=ar[(ar.method=='R')&(ar.role=='same')].set_index('teacher').off
    per['on_y']=ar[(ar.method=='R')&(ar.role=='same')].set_index('teacher').on
    out('per_map',per.reset_index())
    strata=[]
    for nm,b in [('all',s)]+list(s.groupby('layer')):
        ids=b.map_id;u=per[per.index.isin(ids)];d=ds[ds.map_id.isin(ids)]
        o=h[h.map_id.isin(ids)&(h.method=='A1')&h.test.isin(['steer','long','delay','tracking'])].groupby('map_id').success.sum()
        strata.append(dict(layer=nm,screen=len(b),success=int((b.y==0).sum()),failure=int((b.y!=0).sum()),solution=len(d),A1_robust=int((o>=2).sum()),multi_total=int((d.L>1).sum()),focused=len(u),reached=int(u.entry_reached.sum()),different=int(u.new_state.sum()),R_solved=int(u.clean_R.sum()),R_mix=int(u.mix_R.sum()),R_conditional=int(u.eligible.sum()),R_robust=int(u.robust_R.sum()),autonomous_at_parent_on_R_maps=0,autonomous_if_off=int((u.off_y==0).sum()),autonomous_if_on=int((u.on_y==0).sum()),followup='not_run'))
    out('funnel',strata)
    # Fixed quota S, no data sent back into training
    S=[]
    for label,b in [('F',ds[ds.F==1]),('S',ds[ds.S==1]),('S_extra',ds[(ds.S==1)&(ds.F==0)]),('S_lost',ds[(ds.S==0)&(ds.F==1)])]:
        ids=b.map_id
        for m in ['A0','A1']:
            v=h[(h.method==m)&(h.map_id.isin(ids))];j=z[(z.method==m)&z.map_id.isin(ids)]
            S.append(dict(slots=label,method=m,n=len(ids),unseen=int((b.layer=='first').sum()),never=int((b.layer=='never').sum()),recent=int((s.map_id.isin(ids)&(pd.to_numeric(s.seen,errors='coerce')>=90000)).sum()),frequent_proxy_streak3=int((s.map_id.isin(ids)&(pd.to_numeric(s.streak,errors='coerce')>=3)).sum()),old=int((b.source=='old').sum()),long=int((b.L>6).sum()),mix=int(v[v.test=='mix'].success.sum()),robust=int((v[~v.test.isin(['mix','clean'])].groupby('map_id').success.sum()>=2).sum()),long_axis=int(j[j.axis=='long'].pass_axis.sum()),steering=int(j[j.axis=='steer'].pass_axis.sum()),ids=' '.join(map(str,ids))))
    out('quota',S)
    # First and all uses coincide. No repeats of a sample are claimed.
    axes=[]
    for nm,g in [('all',z),('matched_R',z[z.map_id.isin(demo.map_id)]),('focus',z[z.focus==1])]:
        for (m,j),v in g.groupby(['method','axis']):
            t=v[v.large==1]
            axes.append(dict(group=nm,method=m,axis=j,maps=v.map_id.nunique(),first=int(v['first'].sum()),uses=int(v.uses.sum()),large=len(t),saturated=int(t.sat.sum()),nonzero_grad=int((v.grad>0).sum()),independent_dp=int((v.axis_dp>v.ptol).sum()),both_pass=int(v.pass_axis.sum()),negative=int((v.gain< -v.tol).sum()),mae_before=v.error.mean(),mean_gain=v.gain.mean(),direct=v.direct.mean(),refit=v.recap.mean(),shared=v.shared_dp.mean(),cross_abs=v.cross.abs().mean(),clipped=int((v.factor<1).sum()),mean_grad=v.grad.mean()))
    out('axis_summary',axes)
    out('roll_summary',ar.assign(success=(ar.on==0).astype(int),base=(ar.off==0).astype(int),acc=ar.on.isin([1,2]).astype(int),acc_off=ar.off.isin([1,2]).astype(int)).groupby(['role','method']).agg({'map_id':['count','nunique'],'base':'sum','success':'sum','rescue':'sum','loss':'sum','acc':'sum','acc_off':'sum','verified_harm':'sum'}).droplevel(1,axis=1).reset_index().set_axis(['role','method','n','maps','off','success','rescue','loss','acc','acc_off','verified_harm'],axis=1))
    wd=w[(w.rule=='full')&(w.primary==1)].copy()
    out('entry_sensitivity',w[w.rule=='full'].assign(success=(w.y==0).astype(int),acc=w.y.isin([1,2]).astype(int),unreached=(w.fallback=='unreached').astype(int)).groupby(['primary','delta','method']).agg({'map_id':'size','success':'sum','acc':'sum','unreached':'sum','attempts':'sum','unique':'sum','runs':'sum','frames':'sum','seconds':'sum'}).reset_index())
    out('budget',native.groupby('stage').agg({'id':'size','T':'sum','seconds':'sum'}).reset_index())
    out('nominal_cost',w[w.primary==1].groupby(['method','rule'])[['attempts','unique','runs','frames','seconds']].sum().reset_index())
    jobs=tab('candidates')
    out('by_candidate',jobs[jobs.primary==1].assign(early=(jobs.complete==0).astype(int)).groupby(['method','i']).agg({'map_id':'size','duplicate':'sum','early':'sum','clean':'sum','runs':'sum','cost':'sum'}).reset_index())
    # Reproduce the order of F offers, no label-dependent retry or priority.
    online=[]
    for base in [526,534,600]:
        for ix,g in focus.groupby('block'):
            lim=min(144,696-base);spent=frames=0;accepted=[];tried=[]
            for m in g.sort_values('idx').map_id:
                if len(accepted)==4:break
                v=wd[(wd.map_id==m)&(wd.method=='R')].iloc[0]
                if v.runs+spent>lim:break
                spent+=v.runs;frames+=v.frames;tried.append(m)
                if v.y==0:accepted.append(m)
            online.append(dict(base=base,block=ix,cap=lim,spent=spent,frames=frames,tried=len(tried),available=len(g),admitted=len(accepted),unused=4-len(accepted),eligible=' '.join(map(str,accepted)),robust=int(per.loc[accepted].robust_R.sum()) if accepted else 0,scope='shadow_only'))
    out('online_budget',online)
if __name__=='__main__':main()
