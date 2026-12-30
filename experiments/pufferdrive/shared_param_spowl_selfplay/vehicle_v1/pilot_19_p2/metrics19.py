import numpy as np,csv,json
from pathlib import Path
from locate import root
from cohorts17 import read,write
def metrics(path):
    rows=read(path)
    def col(key):return np.array([float(r[key]) if r[key] else np.nan for r in rows]).reshape(-1,3)
    arm=path.parent.name
    k,name=path.stem.split('_')
    y=col('y')
    T=col('T')
    safe=(y==0).astype(float)
    G=col('G')
    pairs=(T[:,:1]>3)&(T[:,1:]>3)
    flip=(safe[:,:1]!=safe[:,1:])&pairs
    tail=T>3
    ok=tail.all(1)
    diff=lambda x:x[:,1:]-x[:,:1]
    out=dict(arm=arm,step=int(k),source=name,entries=len(y),tails=int(tail.sum()),early=int((~tail).sum()),early_success=int(((~tail)&(y==0)).sum()),
        early_spill=int(((~tail)&(y>0)).sum()),eligible=int(ok.sum()),pairs=int(pairs.sum()),flips=int(flip.sum()),lam=col('lam')[0,0],scale=col('scale')[0,0])
    for code in ['real','record','free']:
        p=col(code+'_P')
        v=col(code+'_V')
        dv=diff(v)-diff(G)
        out.update({code+'_'+key:val for key,val in dict(mean=p[tail].mean(),truth=safe[tail].mean(),brier=((p-safe)[tail]**2).mean(),
          diffMSE=(dv[pairs]**2).mean(),diffFlip=(dv[flip]**2).mean() if flip.any() else None,diffSame=(dv[pairs&~flip]**2).mean(),
          hit=int((diff(v)*diff(safe)>0)[flip].sum()),tie=int((diff(v)==0)[flip].sum())).items()})
    out.update(early_goal_mse=np.mean((col('free_early_goal')-((y==0)&~tail))**2),early_risk_mse=np.mean((col('free_early_risk')-((y>0)&~tail))**2),
        free_d4=col('free_d4')[tail].mean(),free_all_brier=np.mean((col('free_safe')-safe)**2))
    cases=[]
    for key in ['real_V','record_V','free_V','record_J','free_J','free_safe','free_goal','free_drive']:
        val=col(key)
        for subset in (['triple','all'] if key in ('free_J','free_safe','free_goal','free_drive') else ['triple']):
            use=ok if subset=='triple' else np.ones(len(ok),bool)
            select=val.argmax(1)
            base=safe[:,0]>0
            end=y[np.arange(len(y)),select]
            save=(~base)&(end==0)&use
            lost=base&(end!=0)&use
            rescue=(~base)&(safe[:,1:]>0).any(1)&use
            cases.append(dict(arm=arm,step=int(k),source=name,key=key,subset=subset,n=int(use.sum()),base=int((base&use).sum()),possible=int(rescue.sum()),
                rescue=int(save.sum()),breaks=int(lost.sum()),lost_crash=int((lost&(end<3)).sum()),net=int(save.sum()-lost.sum()),nonbase=int(((select!=0)&use).sum())))
    return out,cases
if __name__=='__main__':
    out=[];cases=[]
    for path in sorted((root/'diag').glob('*/*_*.csv')):
        if 'objective' in path.name:continue
        row,detail=metrics(path);out.append(row);cases+=detail
    write(root/'diag/summary.csv',out)
    write(root/'diag/decision.csv',cases)
    for r in out:
        if r['source']=='fixed':
            print(r['arm'],r['step'],'Brier x1000',*[round(1000*r[c+'_brier'],2) for c in ['real','record','free']], 'MSE delta x1000',round(1000*r['record_diffMSE'],3),'hit',r['record_hit'],r['flips'])
    for r in cases:
        if r['key']=='free_J' and r['subset']=='all' and r['source']=='own':
            print(r['arm'],r['step'],r['n'],'rescue',r['rescue'],r['possible'],'breaks',r['breaks'])
