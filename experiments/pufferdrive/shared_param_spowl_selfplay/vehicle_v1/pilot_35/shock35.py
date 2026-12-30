"""Supplementary dev interventions only. Excluded from training, selection and all raw results."""
from eval35 import *
from hashlib import sha256
import pandas as pd
D=J/'diagnosis'
def order(pair):
    return sha256(('%d_%d_350001'%pair).encode()).hexdigest()
@torch.inference_mode()
def intervene(actor,traffic,subjects,axis=None,sign=0):
    for lo in range(0,len(subjects),16):
        part=subjects[lo:lo+16];ids=[i for i,t in part];n=len(ids)
        env=model11.VehicleEnv(str(HOME/'maps'),n,EVAL_SEED,1,map_ids=ids,evaluation=True,condition_mode='default',route='Global')
        try:
            active=env.active_mask.astype(bool)
            target=(env.track_ids==np.array([t for _,t in part])[:,None])&active
            assert (target.sum(1)==1).all() and env.max_steps==90
            delta=np.zeros(n);lengths=np.zeros(n,int);y=np.full(active.shape,-1,'i1')
            for t in range(90):
                live=(y<0)&active;lanes=live.any(1)
                if not lanes.any():break
                ix=active&lanes[:,None];x=torch.from_numpy(env.actor_observations()[ix])
                a=np.zeros((*active.shape,2),'f')
                a[ix]=traffic(x).tanh().numpy()
                if actor is not traffic:
                    b=target[ix];a[target&ix]=actor(x[b]).tanh().numpy()
                if t<3 and axis is not None:
                    take=target&live;before=a[take,axis]
                    changed=(before+sign*(.45 if axis==0 else .075)).clip(-1,1)
                    delta[take.any(1)]+=changed-before
                    a[take,axis]=changed
                lengths+=live[target]
                step=env.step_all_agents(a,lanes);hit=step['events']
                final=live&((hit>0)|step['terminated']|step['truncated'])
                y[final]=np.where(hit[final]>0,hit[final],np.where(step['reached'][final],0,3))
            assert (y[active]>=0).all()
            for i,tgt in enumerate(y[target]):
                yield dict(map_id=ids[i],track_id=part[i][1],y=int(tgt),frames=lengths[i],
                    success=int((y[i]==0).sum()),accidents=int(np.isin(y[i],[1,2]).sum()),shift=float(delta[i]))
        finally:env.close()
def reference(k):
    p=J/f'eval_all/{k}.csv'
    v=json.loads(p.with_suffix('.json').read_text())
    assert v['k']==k and v['n']==4861 and v['version']=='raw' and sha(p)==v['csv']
    x=pd.read_csv(p).set_index(['map_id','track_id'])
    assert len(x)==4861 and x.index.is_unique
    return x,v
def save_result(name,k,pairs,versions,base):
    dst=D/f'{name}_{k}.csv'
    if dst.exists():return
    out=[]
    for tag,actor,traffic,axis,sign in versions:
        if (J/'STOP').exists():raise SystemExit
        for r in intervene(actor,traffic,pairs,axis,sign):
            key=r['map_id'],r['track_id']
            out.append(dict(k=k,mode=tag,**r,reference=base[key]))
    df=pd.DataFrame(out)
    temp=dst.with_suffix('.writing')
    df.to_csv(temp,index=False);temp.replace(dst)
    print(name,k,len(pairs),df.groupby('mode').y.apply(lambda y:int((y==0).sum())).to_dict())
def one(k):
    x,r=reference(k);cur,d=get_actor(k);assert r['actor']==d
    if k==1000 or k%10000==0 or k in (155000,225000):
        # Fixed deterministic subset without using scores. SDC in 128 dev scenes.
        keys=sorted(x[x.sdc==1].index,key=order)[:128]
        variants=[('base',cur,cur,None,0)]+[(tag,cur,cur,a,s) for tag,a,s in
            [('long_plus',0,1),('long_minus',0,-1),('turn_plus',1,1),('turn_minus',1,-1)]]
        save_result('impulse',k,keys,variants,x.y.to_dict())
    if k>1000:
        b,u=reference(k-1000);b=b.loc[x.index]
        if r['success']<u['success']:
            prev,t=get_actor(k-1000);assert t==u['actor']
            keys=sorted(x[(b.y==0)&(x.y!=0)].index,key=order)
            save_result('cross',k,keys,[(label,a,t,None,0) for label,a,t in (
                ('oo',prev,prev),('on',prev,cur),('no',cur,prev),('nn',cur,cur))],x.y.to_dict())
    atom(D/f'extra_{k}.json',dict(k=k,actor=d),True)
def main():
    held=lock('shock')
    enforce_strict_fp32(EVAL_SEED,label=RUN+'-supplement');torch.set_num_threads(1)
    while not (J/'STOP').exists():
        todo=[k for k in range(1000,350001,1000) if (J/f'eval_all/{k}.json').exists()
            and (k==1000 or (J/f'eval_all/{k-1000}.json').exists()) and not (D/f'extra_{k}.json').exists()]
        if todo:
            for k in todo:one(k)
        elif len(list(D.glob('extra_*.json')))==350:return
        else:time.sleep(55)
if __name__=='__main__':main()
