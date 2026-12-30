"""Read-only decomposition on common, live dev resets. No simulated actions or optimizer."""
from sim34 import *
import csv,sys
ID=['map_id','scenario_id','track_id']
@torch.no_grad()
def roots():
    with (HOME/'official/dev.csv').open() as f:cases=list(csv.DictReader(f))
    xs=[];ys=[]
    for i in range(0,len(cases),16):
        ids=[int(v['map_id']) for v in cases[i:i+16]]
        e=model11.VehicleEnv(str(HOME/'maps'),len(ids),EVAL_SEED,1,map_ids=ids,evaluation=True,condition_mode='default',route='Global')
        try:
            active=e.active_mask.astype(bool);r=e.actor_observations()[active]
            xs.append(torch.as_tensor(r.copy()))
            for q,t in zip(*np.nonzero(active)):
                ys.append((str(ids[q]),cases[i+q]['scenario_id'],str(int(e.track_ids[q,t]))))
        finally:e.close()
    x=torch.cat(xs);assert x.shape==(4861,1126) and len(set(ys))==4861
    return x,ys
@torch.inference_mode()
def decompose(start,end):
    gate=lock('decompose');x,order=roots()
    def run(k):
        pi,h=get_actor(k)
        e=json.loads((J/f'eval_all/{k}.json').read_text())
        assert e['actor']==h
        with (J/f'eval_all/{k}.csv').open() as f:z=list(csv.DictReader(f))
        assert [tuple(v[t] for t in ID) for v in z]==order
        u=torch.tensor([[float(v['acc0']),float(v['steer_0'])] for v in z])
        y=torch.tensor([int(v['y']) for v in z])
        def part(t):
            f=torch.cat((state_from_obs(t),pi.e(t)),-1)
            X,w=pi.head.parts(f)
            return X,w[...,:2],pi.head.net(f)[...,:2]
        X,v,b=[torch.cat(q) for q in zip(*(part(t) for t in x.split(256)))]
        diff=(v.tanh()-u).abs().amax().item()
        return X.double(),v.double(),b.double(),pi.head.K.double(),u,y,diff
    X,v,b,K,u,y,diff=run(start)
    for k in range(start+1000,end+1,1000):
        x1,v1,b1,k1,u1,y1,diff1=run(k)
        dk=(x1+X)*.5@(k1-K)
        dx=(x1-X)@((K+k1)*.5)
        db=b1-b
        err=(v1-v-dk-dx-db).abs()
        res=[]
        for i,axis in enumerate(('long','steer')):
            lost=(y==0)&(y1!=0)
            for l,ix in [('all',torch.ones_like(lost)),('lost',lost),('new',(y!=0)&(y1==0))]:
                if not ix.any():continue
                r=dict(step=k,axis=axis,cohort=l,n=int(ix.sum()),positive=int((u1[ix,i]>.95).sum()),negative=int((u1[ix,i]<-.95).sum()),
                    pos_to_neg=int(((u[ix,i]>0)&(u1[ix,i]<0)).sum()),neg_to_pos=int(((u[ix,i]<0)&(u1[ix,i]>0)).sum()),
                    batch_max_error=diff1,identity_error=float(err[ix,i].max()))
                for t,q in [('logit',v1),('main',b1),('correction',x1@k1),('hidden',x1[:,:512]@k1[:512]),('physical',x1[:,512:516]@k1[512:516]),
                            ('change',v1-v),('backbone',db),('features',dx),('weights',dk)]:
                    z=q[ix,i];r[t]=float(z.mean());r[t+'_abs']=float(z.abs().mean())
                r['intercept']=float(k1[-1,i]);res.append(r)
            print(k,axis,[(t,round(res[-len(set(q['cohort'] for q in res if q['axis']==axis))][t],3)) for t in ('logit','change','backbone','features','weights','batch_max_error')])
        atom(J/f'diagnosis/reset_{k}.json',res,True)
        X,v,b,K,u,y,diff=x1,v1,b1,k1,u1,y1,diff1
    rows=[]
    for path in sorted((J/'diagnosis').glob('reset_*.json'),key=lambda p:int(p.stem.split('_')[1])):
        rows.extend(json.loads(path.read_text()))
    with (J/'tables/reset_decomposition.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':decompose(*map(int,sys.argv[1:]))
