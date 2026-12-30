"""Independent analysis of immutable raw evaluation tables. No training imports or weight use."""
from history33 import *
import pandas as pd
from collections import Counter
J=D.parent
T=J/'tables'
T.mkdir(exist_ok=True)
def save(name,rows):
    q=pd.DataFrame(rows)
    temp=T/(name+'.part');q.to_csv(temp,index=False,float_format='%.9g');temp.replace(T/(name+'.csv'))
    return q
def delta(b,d):
    dif=(d==0)*1-(b==0)
    lost=(dif<0);rescue=(dif>0)
    return dict(new=int(rescue.sum()),lost=int(lost.sum()),net=int(dif.sum()),kept=int(((b==0)&(d==0)).sum()),
        lost_collision=int((lost&(d==1)).sum()),lost_offroad=int((lost&(d==2)).sum()),lost_timeout=int((lost&(d==3)).sum()),
        from_collision=int((rescue&(b==1)).sum()),from_offroad=int((rescue&(b==2)).sum()),from_timeout=int((rescue&(b==3)).sum()),
        incident_net=int(np.isin(d,[1,2]).sum()-np.isin(b,[1,2]).sum()))
def panel():
    q=np.load(H/'panel.npz',allow_pickle=False)
    ids=q['ids'];ref=pd.MultiIndex.from_arrays([ids[:,0],q['scenarios'],ids[:,1],ids[:,2]],names=ID)
    maps,mid=np.unique(ids[:,0],return_inverse=True)
    hist={(a,int(k)):q[n] for n in q.files if '_' in n for a,k in [n.split('_')]}
    versions={};out={};scores=[];pairs=[];flows=[];aliases=[];steer=[];group=[];ret=[];episodes=[]
    for f in sorted((J/'eval_all').glob('*.json'),key=lambda p:int(p.stem)):
        m=json.loads(f.read_text());k=m['k']
        csvfile=f.with_suffix('.csv')
        assert m['version']=='raw' and m['csv']==sha256(csvfile.read_bytes()).hexdigest()
        x=pd.read_csv(csvfile,dtype={'scenario_id':str}).set_index(ID)
        assert x.index.is_unique and len(x)==4861 and ref.isin(x.index).all()
        x=x.loc[ref];v=x.y.to_numpy(dtype=np.int8)
        counts=np.bincount(v,minlength=4)
        assert tuple(counts)==tuple(m[t] for t in ('success','collision','offroad','timeout'))
        out[k]=v;versions[k]=m['actor'];ang=x.bearing_deg.abs().to_numpy()
        for name,mask in [('lt5',ang<5),('5to20',(ang>=5)&(ang<20)),('ge20',ang>=20),('sdc',ids[:,2]==1),('traffic',ids[:,2]==0)]:
            co=np.bincount(v[mask],minlength=4)
            group.append(dict(k=k,group=name,n=mask.sum(),success=co[0],collision=co[1],offroad=co[2],timeout=co[3]))
        u=x[[f'steer_{j}' for j in range(11)]].to_numpy()
        valid=np.isfinite(u[:,10])
        for mode,mask in [('t0',valid),('ge20',valid&(ang>=20))]:
            w=u[mask];peak=np.abs(w[:,0])>=.2
            close=np.abs(w[:,1:])<=.1
            first=np.where(close.any(1),close.argmax(1)+1,11)
            steer.append(dict(k=k,group=mode,n=len(w),strong=peak.sum(),within10=((first<=10)&peak).sum(),
                median_return=np.median(first[(first<=10)&peak]) if ((first<=10)&peak).any() else np.nan,
                **{'t'+str(i):a for i,a in enumerate(np.abs(w).mean(0))}))
        scores.append(m)
        extra=D/f'check_{k}.json'
        if extra.is_file():aliases.extend(json.loads(extra.read_text())['impulse'])
        for a in ['29','31','32']:
            y=hist.get((a,k))
            if y is None:pairs.append(dict(k=k,ref=a,available=False));continue
            c=np.bincount(y,minlength=4)
            pairs.append(dict(k=k,ref=a,available=True,ref_success=c[0],ref_collision=c[1],ref_offroad=c[2],ref_timeout=c[3],
                       success=counts[0],**delta(y,v)))
    if not out:return
    # One resample per map, including all cars in that map; shared weights for all pointwise comparisons.
    W=np.random.default_rng(330001).multinomial(len(maps),np.full(len(maps),1/len(maps)),size=3000).astype(float)
    den=W@np.bincount(mid)
    def ci(v):
        z=W@np.bincount(mid,weights=v)/den
        return np.quantile(z,[.025,.975])*100
    for row in pairs:
        if row['available']:
            y=hist[row['ref'],row['k']];v=out[row['k']]
            row['lo_pp'],row['hi_pp']=ci((v==0)*1-(y==0))
            row['incident_lo_pp'],row['incident_hi_pp']=ci(np.isin(v,[1,2])*1-np.isin(y,[1,2]))
    for gap in (1000,10000):
        lastloss=np.zeros(len(ids),int);before=np.zeros(len(ids),bool);ever=np.zeros(len(ids),bool)
        for k,d in out.items():
            if k%gap:continue
            if k-gap in out:
                b=out[k-gap]
                lose=(b==0)&(d!=0);gain=(b!=0)&(d==0)
                row=dict(k=k,gap=gap,again=int((lose&(lastloss>0)).sum()),repair=int((gain&ever).sum()),
                    first=int((gain&~ever).sum()),lost_after_gain=int((lose&before).sum()),**delta(b,d))
                row['lo_pp'],row['hi_pp']=ci((d==0)*1-(b==0));flows.append(row)
                lastloss+=lose;before=gain
            ever|=(d==0)
        if gap==1000:
            meta=ref.to_frame(index=False);meta['ever_ok']=ever;meta['losses']=lastloss
            ys=np.stack(list(out.values()),1)
            steps=np.array(list(out));meta['first_k']=np.where(ever,steps[(ys==0).argmax(1)],0)
            meta['last_y']=ys[:,-1];meta['passed']=np.sum(ys==0,1);meta['most_recent_k']=steps[-1]
            save('per_car',meta);np.savez_compressed(D/'safety_panel.npz',ids=ids,scenarios=q['scenarios'],y=ys,k=steps)
    if set(range(50000,60001,1000))<=out.keys():
        mesh={a:{k:hist[a,k] for k in range(50000,60001,1000)} for a in ('29','31','32')}
        mesh['33']=out
        success={a:np.stack([v[k]==0 for k in range(50000,60001,1000)]) for a,v in mesh.items()}
        fixed=q['fixed'];common=fixed&success['33'][:2].all(0)
        assert fixed.sum()==2339
        for a,v in success.items():
            init=v[:2].all(0)
            for tag,scope in [('fixed',fixed),('common',common),('own',init)]:
                stay=v[2:].all(0)
                ret.append(dict(ref=a,scope=tag,n=scope.sum(),initial=(init&scope).sum(),all9=(scope&stay).sum(),
                   all11=(scope&init&stay).sum(),absolute9_pct=100*(scope&stay).sum()/scope.sum(),absolute11_pct=100*(scope&init&stay).sum()/scope.sum(),
                   **{f'ok_{j+50}':(item&scope).sum() for j,item in enumerate(v)}))
        save('retention',ret)
    for k,v in out.items():
        if k%10000:continue
        for gap in [10000,30000,50000,100000]:
            seq=list(range(k,k+gap+1,10000))
            if not all(i in out for i in seq):continue
            mask=v==0
            episodes.append(dict(start=k,gap=gap,acquired=mask.sum(),kept_all=(np.stack([out[i]==0 for i in seq]).all(0)).sum(),kept_last=(mask&(out[k+gap]==0)).sum()))
    if episodes:save('survival',episodes)
    save('performance',scores);save('paired',pairs);save('groups',group);save('steer',steer)
    if flows:save('flow',flows)
    if aliases:save('response',aliases)
    print('EVAL',len(scores),m['k'],m['success'],m['collision'],m['offroad'],m['timeout'])
    for r in pairs[-3:]:print(r)
if __name__=='__main__':panel()
