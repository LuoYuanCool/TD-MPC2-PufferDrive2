"""One descriptive split from reset geometry. No policy, actions or logged future."""
from sim34 import *
import csv
cases=list(csv.DictReader(open(HOME/'official/dev.csv')))
res=[]
for start in range(0,len(cases),16):
    ids=[int(z['map_id']) for z in cases[start:start+16]]
    e=model11.VehicleEnv(str(HOME/'maps'),len(ids),EVAL_SEED,1,map_ids=ids,evaluation=True,condition_mode='default',route='Global')
    try:
        for i,m in enumerate(ids):
            n=int(e.active_mask[i].sum());a=e.dump(i)[:n]
            assert np.all(a[:,3]==1)
            pos,v=a[:,6:8],a[:,9:11]
            dp=pos[:,None,:]-pos[None,:,:];dv=v[:,None,:]-v[None,:,:]
            t=-(dp*dv).sum(2)/np.maximum((dv**2).sum(2),1.e-8)
            close=(np.linalg.norm(dp+t[:,:,None]*dv,axis=2)<=5)&(t>0)&(t<=3)
            for j in range(n):res.append([m,int(e.track_ids[i,j]),int(close[j].sum()),float(np.linalg.norm(v[j]))])
    finally:e.close()
assert len(res)==4861
with open(J/'comparison/geometry.csv','w') as f:
    w=csv.writer(f);w.writerow(['map_id','track_id','closing','v']);w.writerows(res)
print('initial approaching pairs',sum(y[2] for y in res)//2)
