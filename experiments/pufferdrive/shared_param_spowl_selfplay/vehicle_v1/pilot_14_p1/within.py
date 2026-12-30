"""Post hoc robustness. Evaluate ALL safe-failure pairs within maps, no action search."""
from behavior_stats import OUT, ci, pd, np
tab=[]
for name in ['D300','C275','C300']:
    x=pd.read_csv(OUT/'value'/f'{name}_000.csv',low_memory=False)
    x=x[(x.group=='turn')&(x.t==0)&(x.h==3)&~x.arm.str.startswith('G')&(x.changed==1)]
    for reverse in [True,False]:
        pool=x if reverse else x[~x.arm.str.contains('-100')]
        for ix,rows in pool.groupby('map_id'):
            base_success=rows.b_y.iloc[0]==0
            for mask,select in [('all',rows),('alive',rows[rows.end>3])]:
                if mask=='alive' and rows.b_end.iloc[0]<=3:continue
                for score in (['plan_u','plan_g','plan_p','plan_d','s_plan_u'] if mask=='all' else ['plan_u','plan_g','plan_p','s_plan_u','wm_u','real_u','obs_u','wm_g','real_g']):
                    rule=-1 if score.endswith('_p') else 1
                    dif=rule*(select[score]-(select['b_'+score] if score!='s_plan_u' else 0))
                    safe=select.y.eq(0)
                    left=dif[safe].to_numpy()
                    right=dif[~safe].to_numpy()
                    if base_success:left=np.append(left,0.)
                    else:right=np.append(right,0.)
                    if not len(left)*len(right):continue
                    gap=left[:,None]-right
                    assert np.isfinite(gap).all()
                    tab.append(dict(model=name,reverse=reverse,pool=mask,score=score,map_id=ix,base_success=base_success,
                        pairs=gap.size,right=(gap>0).sum(),ties=(gap==0).sum(),accuracy=(gap>0).mean(),gap=gap.mean()))
data=pd.DataFrame(tab)
data.to_csv(OUT/'within_map.csv',index=False)
res=[]
for key,q in data.groupby(['model','reverse','pool','score','base_success']):
    x=q.accuracy
    lo,hi=ci(x) if len(x)>1 else (np.nan,np.nan)
    res.append(dict(zip(['model','reverse','pool','score','base_success'],key),n=len(x),pairs=q.pairs.sum(),right=q.right.sum(),
        ties=q.ties.sum(),accuracy=100*x.mean(),lo=lo,hi=hi,gap=q.gap.mean()))
pd.DataFrame(res).to_csv(OUT/'within_summary.csv',index=False)
