from sim15 import *
dest=OUT/'scale'
dest.mkdir(exist_ok=True)
base=dict(np.load(OUT/'base/I909.npz'))
ids=np.flatnonzero(base['y'])[:24]
records=read(OUT/'base/I909.csv')
models=load(['I909']+TCH)
idx=np.repeat(ids,len(TCH)*7)
tr=np.tile(np.repeat(np.arange(2,6),7),len(ids))
h=np.tile([3,6,10,15,20,30,40],len(ids)*4)
r=[records[i] for i in idx]
res=simulate(r,models,dest,'scale',np.where(np.arange(90)<h[:,None],tr[:,None],1))
common(res,idx,base,np.ones(len(idx),int))
for j in range(0,len(idx),7):
    for k in range(6):
        m=min(res['end'][j+k],h[j+k])
        assert np.array_equal(res['a'][j+k,:m],res['a'][j+6,:m])
check=simulate([records[i] for i in ids],models,dest,'control',1)
common(check,ids,base,base['end'][ids])
for k in ('y','end','a'):assert np.array_equal(check[k],base[k][ids])
write(dest/'scale.csv',[dict(map_id=r[j]['map_id'],h=h[j],teacher=TCH[tr[j]-2],y=y,end=t,hand=int(t>h[j])) for j,(y,t) in enumerate(zip(res['y'],res['end']))])
for m in np.unique(h):
    print(m,(res['y'][h==m]==0).sum(),((res['y'][h==m]==0)&(res['end'][h==m]>m)).sum())
print('controls passed')
