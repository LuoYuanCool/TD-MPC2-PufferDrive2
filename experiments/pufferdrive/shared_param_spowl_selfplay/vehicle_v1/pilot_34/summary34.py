"""Independent, compact run tables and curves. Never read by the training process."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from score34 import J,A,D,save
from audit34 import lines
def summary():
    s=pd.read_csv(D/'raw_scores.csv');k=int(s.step.max())
    s['arm']=34
    q=pd.read_csv(A/'history.csv');q['rate']=q.success/48.61;q['incident']=q.offroad+q.collision
    scored=pd.concat([q,s],ignore_index=True)
    def periods():
        for a,g in scored.groupby('arm'):
            for lo,hi,stride in [(30000,40000,1000),(60000,80000,1000),(100000,350000,10000),(300000,350000,10000)]:
                if k<lo:continue
                steps=np.arange(lo,hi+1,stride)
                r=g[g.step.isin(steps)]
                if not len(r):continue
                yield dict(arm=a,start=lo,end=hi,stride=stride,n=len(r),expected=len(steps),complete=len(r)==len(steps),
                     mean_pct=r.rate.mean(),std_pct=r.rate.std(ddof=0),mean_inc=r.incident.mean(),mean_col=r.collision.mean(),
                     mean_off=r.offroad.mean(),mean_timeout=r.timeout.mean(),worst=r.success.min(),best=r.success.max())
    if k>=30000:save('time_windows',periods())
    w=s[s.step%10000==0].copy()
    if len(w):
        w['over']=w.success>=4618
        w['sum10']=w.over.rolling(10).sum()
        w['mean10']=w.rate.rolling(10).mean()
        w['stable']=(w.sum10>=8)&(w.mean10>=95)&(w.step-w.step.shift(9)==90000)
        save('stable',w)
    gates=[]
    for z in lines(J/'logs/gates.jsonl'):
        if z['s']>k:break
        for i in range(3):
            scores=z['scores'][i] if z['scores'] else {}
            gates.append(dict(step=z['s'],extra=z['extra'],candidate='ABC'[i],selected=int(z['win']==i),
                  written=int(z['written'] and z['win']==i),simulated=z['real']>0 and (i==0 or z['real']>32),
                  scenes=z['real'],vehicles=z['vehicles'],d=z['d'],proposal=z['c'],post=z['post'],**scores))
    save('candidate_totals',gates)
    follow=list(lines(J/'logs/follow.jsonl'))
    end=J/'diagnosis/follow350.json'
    if end.exists():follow+=json.loads(end.read_text())['follow']
    rows=[];joint={}
    for v in follow:
        if v['check']>k:continue
        passed=np.array(v['y'])==0;old=v['old'];g=v['gap']
        introduction=v['k'],v['m']
        joint.setdefault(introduction,{})[g]=bool(v['joint'])
        rows.append(dict(b=v['k'],map=v['m'],step=v['check'],gap=g,targets=len(v['new']),regained=v['restored'],all_targets=v['target'],
            previous=len(old),kept=int(passed[old].sum()),joint=v['joint'],incidents_added=v['harm'],net=v['net'],
            mode=v['mode'],new_only=sum(u=='first' for u in v['gain_type']),old_repaired=sum(u=='repair' for u in v['gain_type'])))
    if rows:
        d=pd.DataFrame(rows);save('follow_events',d)
        by_gap=[]
        for gap,g in d.groupby('gap'):
            l=[v for v in joint.values() if gap in v]
            uninterrupted=sum(all(v.get(t,False) for t in (1000,3000,10000,30000) if t<=gap) for v in l)
            by_gap.append(dict(gap=gap,events=len(g),uninterrupted_joint=uninterrupted,**g.drop(columns=['b','map','step','gap','mode']).sum().to_dict()))
        save('follow_by_gap',by_gap)
    r=pd.read_csv(D/'mechanisms.csv');r=r[r.k<=k]
    probes=[]
    for x in sorted((J/'proof').glob('probe_*.json'),key=lambda p:int(p.stem.split('_')[-1])):
        z=json.loads(x.read_text())
        if z['step']>k:break
        probes.append({n:a for n,a in z.items() if isinstance(a,(float,int))})
    save('gradient_probes',probes)
    peak=s.loc[s.success.idxmax()]
    print('dev k/last/best_k/best/peak_drawdown',k,int(s.iloc[-1].success),int(peak.step),int(peak.success),int((s.success.cummax()-s.success).max()))
    chart(scored,r)
def chart(all_scores,r):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    prop=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc')
    g=all_scores[all_scores.arm==34]
    fig,axes=plt.subplots(3,1,figsize=(12,8.8),gridspec_kw={'height_ratios':[2,1,1]},sharex=True,layout='constrained')
    a,b,c=axes
    for arm,color in [(29,'#33638c'),(31,'#a45638'),(32,'#83759a'),(33,'#b08e28'),(34,'#007863')]:
        h=all_scores[(all_scores.arm==arm)&(all_scores.step<=g.step.max())]
        if h.empty:continue
        a.plot(h.step/1000,h.rate,color=color,lw=1.8 if arm==34 else 0,marker='o' if arm!=34 or len(h)<5 else None,ms=3.8,label='31-D' if arm==31 else str(arm))
    a.axhline(95,ls='--',lw=1.1,color='#465664')
    a.legend(ncol=5,frameon=False,loc='lower right');a.set_ylim(0,101)
    a.set_title('Pilot34    同一 raw Actor 全车自博弈    ·    768 图，4,861 辆车',loc='left',fontproperties=prop,fontsize=15)
    a.set_ylabel('安全到达率（%）',fontproperties=prop)
    for col,label,color in [('collision','碰撞','#b14a46'),('offroad','驶出','#956924'),('timeout','超时','#506293')]:
        b.plot(g.step/1000,g[col],label=label,color=color,lw=1.3,marker='.' if len(g)<5 else None)
    b.set_ylabel('未成功车辆数',fontproperties=prop);b.legend(prop=prop,frameon=False,ncol=3)
    for key,label,color in [('K_write','K 写入','#007863'),('dir3_applied','确定性方向合入','#25578a'),('response_nz_nonzero','纠偏响应非零','#ae5d46')]:
        c.plot(r.k/1000,r[key],label=label,color=color,lw=1.3,marker='.' if len(r)<5 else None)
    c.set_ylabel('每千步有效次数',fontproperties=prop);c.set_xlabel('正式更新（千步）',fontproperties=prop)
    c.legend(prop=prop,frameon=False,ncol=3)
    for ax in axes:
        ax.grid(axis='y',color='#e0e5e9');ax.spines[['top','right']].set_visible(False)
    fig.savefig(J/'curve34.png',dpi=160);plt.close(fig)
if __name__=='__main__':summary()
