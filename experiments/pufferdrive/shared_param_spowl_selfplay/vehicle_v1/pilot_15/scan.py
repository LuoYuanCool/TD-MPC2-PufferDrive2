"""All k, sliding windows, same-state teacher re-entry. Boundary branches use prefixes."""
import sys
from sim15 import *
name,mode=sys.argv[1:3]
path=OUT/name
r=read(path/'chosen.csv')
n=len(r)
idx=np.array([int(v['idx']) for v in r])
T=np.array([int(v['T']) for v in r])
s=np.array([int(v['start']) for v in r])
teachers=np.array([TCH.index(v['teacher'])+2 for v in r])
tape=np.load(path/'tape.npy')
ts=np.arange(90)
m=np.arange(n)
def select(i):
    return [r[j] for j in i]
def strip(j):
    return {k:v for k,v in r[j].items() if k not in ('y','end','hand','changed','a0','s0')}
if mode=='ref':
    ag=load([name]+TCH)
    base=dict(np.load(OUT/'base'/f'{name}.npz'))
    # New independent closed-loop execution including real teacher commands.
    route=np.where((ts>=s[:,None])&(ts<(s+T)[:,None]),teachers[:,None],1)
    tr=simulate(r,ag,path,'ref',route,record=True)
    common(tr,idx,base,s+1)
    assert (tr['y']==0).all() and np.array_equal(tr['end'],[int(v['end']) for v in r])
    live=ts<tr['end'][:,None]
    np.testing.assert_array_equal(tr['a'][live],tape[live])
    save(path/'ref.npz',tr)
    print('reference replay passed',n,T.sum(),(tr['end']>s+T).sum())
elif mode in ('prefix','I910','I911'):
    own=mode=='prefix'
    ag=load([name if own else mode])
    ref=np.load(path/'ref.npz')
    # Y0 and YT come from the unassisted and the verified reference runs.
    i,k=map(np.array,zip(*[(j,l) for j in m for l in range(0,T[j]+1) if not own or 0<l<T[j]]))
    limit=s[i]+k
    tr=simulate(select(i),ag,path,mode,(ts>=limit[:,None]).astype(int),tape[i])
    common(tr,i,ref,np.minimum(limit+1,ref['end'][i]))
    data={(j,l):(y,e) for j,l,y,e in zip(i,k,tr['y'],tr['end'])}
    if own:
        for j in m:
            data[j,0]=int(r[j]['orig']),int(r[j]['orig_end'])
            data[j,T[j]]=0,int(r[j]['end'])
    out=[dict(strip(j),k=l,y=y,end=e,hand=int(e>s[j]+l)) for (j,l),(y,e) in sorted(data.items())]
    write(path/(mode+'.csv'),out)
    save(path/(mode+'.npz'),tr)
elif mode in ('3','5'):
    width=int(mode)
    ag=load([name]+TCH)
    ref=np.load(path/'ref.npz')
    x=ref['x']
    # b=T is equivalent to the prefix a. Do not spend a rollout on it.
    jobs=[(j,l,l+width) for j in m for l in range(T[j]-width)]
    jobs.sort(key=lambda job:teachers[job[0]])
    i,a,b=map(np.array,zip(*jobs))
    cut=(s[i]+a)[:,None]
    resume=(s[i]+b)[:,None]
    release=(s[i]+T[i])[:,None]
    route=np.where(ts<cut,0,np.where((ts>=resume)&(ts<release),teachers[i,None],1))
    tr=simulate(select(i),ag,path,'w'+mode,route,tape[i])
    common(tr,i,ref,cut[:,0]+1)
    save(path/('w'+mode+'.npz'),tr)
    write(path/('w'+mode+'.csv'),[dict(j=j,a=l,b=h,at=y,at_end=e) for (j,l,h),y,e in zip(jobs,tr['y'],tr['end'])])
elif mode=='pack':
    ref=np.load(path/'ref.npz')
    obs=ref['x']
    pref={(int(v['idx']),int(v['k'])):(int(v['y']),int(v['end'])) for v in read(path/'prefix.csv')}
    rows=[]
    delta=np.zeros((n,40),int)
    credit=np.zeros((n,40),'f')
    x=np.zeros((n,40,1126),'f')
    act=np.zeros((n,40,2),'f')
    for j in m:
        sl=slice(s[j],s[j]+T[j])
        x[j,:T[j]]=obs[j,sl]
        act[j,:T[j]]=tape[j,sl]
        delta[j,:T[j]]=np.diff([int(pref[idx[j],k][0]==0) for k in range(T[j]+1)])
    for w in (3,5):
        at={(int(v['j']),int(v['a'])):(int(v['at']),int(v['at_end'])) for v in read(path/f'w{w}.csv')}
        for j in m:
            c=np.zeros(T[j])
            count=c.copy()
            for l in range(max(1,T[j]-w+1)):
                h=min(T[j],l+w)
                ya,ea=pref[idx[j],l]
                yt,et=pref[idx[j],h]
                y,e=at[j,l] if h<T[j] else (ya,ea)
                c[l:h]+=y!=0
                count[l:h]+=1
                phase=['early','mid','late'][int(3*(l+h)/2/T[j])]
                rows.append(dict(strip(j),a=l,b=h,width=w,tt=0,at=y,ta=yt,aa=ya,speed=x[j,l,2]*100,
                                 bearing=np.degrees(np.arctan2(x[j,l,1],x[j,l,0])),phase=phase,
                                 at_end=e,ta_end=et,aa_end=ea,tt_end=int(r[j]['end']),resume=int(e>s[j]+h)))
            if w==5:credit[j,:T[j]]=c/count
    write(path/'windows.csv',rows)
    assert (delta.sum(1)==1).all()
    diverse=sum(np.ptp(c[:k])>0 for c,k in zip(credit,T))
    print('segments, frames, distinct w5, plus/minus',n,T.sum(),diverse,(delta==1).sum(),(delta==-1).sum())
    np.savez_compressed(path/'demo.npz',x=x,a=act,n=T,mid=np.array([int(v['map_id']) for v in r]),delta=delta,credit=credit)
    assert n>=50 and diverse>=25
