"""Read-only counts for Pilot24. Run locally beside the execution prompt.
The program cannot certify simulator provenance, actor updates or continued training.
"""
from pathlib import Path
import argparse, hashlib, json
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
K = ["map_id","scenario_id","track_id"]
T = [110000,120000]
S = 20261224

def check(x,msg):
    if not x: raise ValueError(msg)

def load(p,digest=None):
    if digest: check(hashlib.sha256(p.read_bytes()).hexdigest()==digest,"input changed "+str(p))
    return pd.read_csv(p,dtype={"scenario_id":"string"},keep_default_na=False,encoding="utf-8-sig")

def align(q,n,ix=None):
    check(len(q)==q.map_id.nunique()==q.scenario_id.nunique()==n,"roster size or duplicates")
    check(not q[K].astype(str).eq('').any().any(),"empty key")
    q=q.set_index(K).sort_index()
    if ix is not None: check(q.index.equals(ix),"map/scenario/track mismatch")
    return q

def scores(q,ix):
    q=align(q,len(ix),ix)
    check(q.y.isin(range(4)).all() and q.steps.isin(range(1,91)).all(),"outcome/steps")
    return q.y.to_numpy(dtype=int)

def raw(root,pool,arm,ks,ix):
    out=[]
    for k in ks:
        q=load(root/pool/arm/(str(k)+".csv"))
        check(q['mode'].eq("raw").all() and q.k.eq(k).all() and q.arm.eq(arm).all(),"arm/step/raw")
        if "pool" in q:check(q.pool.eq(pool).all(),"pool label")
        out.append(scores(q,ix))
    return np.column_stack(out)

def stats(a,old=None,never=None):
    ok=a==0
    d=dict(nodes=ok.sum(0).tolist(),success=int(ok.sum()),acc=int(np.isin(a,[1,2]).sum()),
           collisions=int((a==1).sum()),offroad=int((a==2).sum()),timeouts=int((a==3).sum()),
           twice=int(ok.all(1).sum()))
    if old is not None:
        d.update(old_twice=int(ok[old].all(1).sum()),new_twice=int(ok[~old].all(1).sum()),
                 lost_at_least_once=int((~ok[old].all(1)).sum()),old_to_acc=int(np.isin(a[old],[1,2]).any(1).sum()))
    if never is not None:d['never_twice']=int(ok[never].all(1).sum())
    return d

def paired(a,b,groups=None):
    diff=(a==0).astype(int)-(b==0).astype(int)
    dv=diff.mean(1)
    rnd=np.random.default_rng(S)
    groups=[np.arange(len(dv))] if groups is None else groups
    check(sorted(np.concatenate(groups).tolist())==list(range(len(dv))),"unbalanced bootstrap")
    bs=np.zeros(10000)
    for group in groups:
        for i in range(0,10000,250):
            bs[i:i+250]+=dv[rnd.choice(group,size=(250,len(group)))].sum(1)/len(dv)
    return dict(net=int(diff.sum()),delta_nodes=diff.sum(0).tolist(),gain=int((diff==1).sum()),
                lost=int((diff==-1).sum()),old_to_acc=int(((b==0)&np.isin(a,[1,2])).sum()),
                pp=float(dv.mean()*100),ci95_pp=(np.quantile(bs,[.025,.975])*100).tolist())

def probe():
    tab=load(HERE/'Pilot24_P0固定复核名单.csv','fca380ef51ee973b80f4369c8be103ce5f1961d05d7463ca22dfb301c4912270')
    tab=align(tab,512)
    check(sorted(tab.stratum.value_counts())==[128]*4,"P0 strata")
    return tab

def screen0(root):
    tab=probe()
    runs={'P':np.repeat(raw(root,'probe','P',[0],tab.index),2,axis=1)}
    runs.update({arm:raw(root,'probe',arm,[256,512],tab.index) for arm in "ABC"})
    q={key:stats(v) for key,v in runs.items()}
    groups=[np.flatnonzero(tab.layer.to_numpy()==k) for k in sorted(tab.layer.unique())]
    pairs={key:paired(runs['C'],runs[key],groups) for key in ['P','A','B']}
    checks=dict(above_parent=pairs['P']['net']>0,end_above_parent=pairs['P']['delta_nodes'][1]>0,
        no_more_acc=q['C']['acc']<=q['P']['acc'],above_B=pairs['B']['net']>0,at_least_A=pairs['A']['net']>=0)
    weak=[]
    for name in ['P','B']:
        v=pairs[name]
        if 0<v['net']<=2 and v['ci95_pp'][0]<=0<=v['ci95_pp'][1]:weak.append(name)
    return dict(stats=q,C_minus=pairs,checks=checks,small_gain_uncertain=weak,
                interpretation='descriptive only; scores never stop P0 or block P1')

def dev_checks(x):
    return dict(success=x['success']>=1293,acc=x['acc']<=216,timeouts=x['timeouts']<=28,
        each_F=x['nodes'][0]>=612 and x['nodes'][1]>=599,last=x['nodes'][1]>=646,
        kept=x['old_twice']>=542,added=x['new_twice']>=21,never=x['never_twice']>=3)

def baseline(root=None):
    f=ROOT/'2026-12-24_Pilot22_成功率瓶颈与控车目标复核'
    h=load(ROOT/'2026-12-23_Pilot20_持续学习与95目标复核'/'逐场跨节点记录.csv',
      '3cd9b478cf94b6edb24c567010afb348bc3967e43f880c4de095a19ea853d373')
    h=align(h,768)
    old=h.D100.eq(0).to_numpy()
    never=h[[f'D{i}' for i in range(10,101,10)]].ne(0).all(axis=1).to_numpy()
    check((old.sum(),never.sum())==(646,33),"history cohorts")
    ref=load(f/'reference.csv','992ad9affec01f675177ebc0d802bed386c88c81d95928eb1a30427c30926f03')
    pts=load(f/'parts.csv','2280d004ce77109981b2fc38e6f93cd517352d25c84d36b74d46617d41350788')
    out={}
    for name,n in [('dev',768),('diagnostic',512)]:
        a=ref[(ref.pool==name)&(ref.arm=='D20')&(ref.k==100000)]
        b=pts[pts.pool==name]
        ix=align(a[a['mode']=='raw'],n,h.index if name=='dev' else None).index
        def frozen(mode):
            y=scores(a[a['mode']==mode],ix)
            return np.column_stack([y,y])
        def live(arm,mode):
            return np.column_stack([scores(b[(b.arm==arm)&(b['mode']==mode)&(b.k==k)],ix) for k in T])
        runs={'parent':frozen('raw'),'frozen_avg100':frozen('avg100'),'F':live('F','raw'),
              'D20':live('D20','raw'),'D20_avg':live('D20','avg')}
        if name=='dev':
            check(np.array_equal(runs['parent'][:,0],h.D100.to_numpy()),'parent vector')
            check(np.array_equal(runs['D20'],h[['D110','D120']].to_numpy()),'D20 vector')
        cohorts=(old,never) if name=='dev' else ()
        table={k:stats(v,*cohorts) for k,v in runs.items()}
        expected=[1292,1316,1211,1191,1297] if name=='dev' else [822,832,810,819,848]
        check([v['success'] for v in table.values()]==expected,'historical results')
        part={'reference':table}
        if root:
            cand=raw(root,name,'P24C',T,ix)
            v=stats(cand,*cohorts)
            checks=dev_checks(v) if name=='dev' else dict(success=v['success']>822,acc=v['acc']<=170)
            part.update(candidate=v,checks=checks,paired_vs={k:paired(cand,y) for k,y in runs.items()},
                        interpretation='reference targets only; not a stop condition')
        out[name]=part
    return out

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--p0',type=Path)
    ap.add_argument('--p1',type=Path)
    ap.add_argument('--follow',type=Path)
    args=ap.parse_args()
    result=dict(authorizes_training=False,can_stop_training=False,scope='point counts and paired map bootstrap only',
                probe_strata=probe().layer.value_counts().to_dict(),historical_and_P1=baseline(args.p1))
    if args.p0: result['P0']=screen0(args.p0)
    if args.follow:
        ref=load(ROOT/'2026-12-24_Pilot22_成功率瓶颈与控车目标复核'/'reference.csv')
        hv=align(load(ROOT/'2026-12-23_Pilot20_持续学习与95目标复核'/'逐场跨节点记录.csv'),768)
        result['follow']={}
        for name,n in [('dev',768),('diagnostic',512)]:
            y=align(ref[(ref.pool==name)&(ref['mode']=='raw')&(ref.arm=='D20')&(ref.k==100000)],n)
            v=raw(args.follow,name,'P24C',[130000,140000],y.index)
            main=raw(args.follow,name,'P24C',T,y.index)
            old=y.y.to_numpy()==0
            never=None
            if name=='dev':
                check(hv.index.equals(y.index),'dev identity')
                never=hv[[f'D{i}' for i in range(10,101,10)]].ne(0).all(axis=1).to_numpy()
            rec=dict(raw=stats(v,old,never),vs_parent=paired(v,np.repeat(y.y.to_numpy()[:,None],2,axis=1)),
                     vs_first_two_nodes=paired(v,main),passed_all_four=int(((main==0)&(v==0)).all(1).sum()),
                     retained_from_120=int(((main[:,1]==0)&(v==0).all(1)).sum()),
                     novel_at_120_still_both=int(((~old)&(main[:,1]==0)&(v==0).all(1)).sum()))
            if name=='dev':rec['vs_D20_same_nodes']=paired(v,hv[['D130','D140']].to_numpy())
            result['follow'][name]=rec
    print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
