"""Native all-car feedback. Every job controls a whole scene from reset."""
from net35 import *
from isolate35 import pool
import sys,numpy as np
guard()
os.environ['P11_WOMD']='0'
sys.path.insert(0,str(HOME.parent/'pilot_11'))
import model11
from common_sp import enforce_strict_fp32,EVAL_SEED
model11.env._private_bridge.__globals__['BUILD']=J/'cache'
torch.set_num_threads(1)
enforce_strict_fp32(EVAL_SEED,label=RUN+'-search')
assert EVAL_SEED==20261119
def job(m,kind='base',rules=(),**extra):
    rules=[(int(i),int(t),int(u),float(a),float(b)) for i,t,u,a,b in rules]
    cars=[q[0] for q in rules]
    assert len(set(cars))==len(cars) and all(0<=v[1]<v[2]<=90 for v in rules)
    return dict(m=int(m),kind=kind,cars=cars,rules=rules,start=min((q[1] for q in rules),default=0),end=max((q[2] for q in rules),default=90),**extra)
def outputs(model,x):
 # Same GEMM dimensions across replays, including one-car counterfactuals.
 n=len(x);pad=(-n)%64
 if pad:x=np.pad(x,((0,pad),(0,0)))
 return model(torch.from_numpy(x)).tanh().numpy()[:n]
class Sim:
 def __init__(self,actors):
    self.actors=actors;self.count=0;self.frames=0
 @torch.inference_mode()
 def drive(self,jobs):
    for i in range(0,len(jobs),32):
        yield from self.batch(jobs[i:i+32])
 @torch.inference_mode()
 def batch(self,js):
    ids=[q['m'] for q in js];n=len(ids)
    assert set(ids)<=pool
    env=model11.VehicleEnv(str(HOME/'maps'),n,EVAL_SEED,1,map_ids=ids,evaluation=True,condition_mode='default',route='Global')
    try:
        assert env.max_steps==90 and all(e.dt==.1 for e in env.envs)
        scenes=[env.identity(i)['scenario_id'] for i in range(n)]
        active=env.active_mask.astype(bool)
        lane,slot=np.nonzero(active);N=len(slot);sizes=active.sum(1);offset=np.r_[0,sizes.cumsum()]
        assert (slot==np.arange(N)-offset[lane]).all()
        take=np.zeros(N,bool);begin=np.zeros(N,int);finish=np.zeros(N,int);delta=np.zeros((N,2),'f')
        base=js[0]['kind']=='base'
        teachers={};pulses=[]
        flag=np.zeros(N,'u1')
        for i,q in enumerate(js):
            for c,t,u,ax,ay in q['rules']:
                assert 0<=c<sizes[i]
                j=offset[i]+c;take[j]=True;begin[j]=t;finish[j]=u;delta[j]=(ax,ay)
                if q.get('teacher') is not None:
                    teachers.setdefault(q['teacher'],np.zeros(N,bool))[j]=True
                flag[j]=1 if q['kind'] in ('handoff','recheck','feedback','remove') else 2
            if 'pulse' in q:
                c,l,h,x,y=q['pulse'];pulses.append((offset[i]+c,l,h,np.array([x,y],'f')))
        X=np.zeros((N,90,1126),'f');A=np.zeros((N,90,2),'f');D=np.zeros_like(A)
        R=np.zeros((N,90),dtype="f");mask=np.zeros((N,90),"u1");E=np.zeros((N,90),np.uint8);Y=np.full(N,-1,int);T=np.zeros(N,int)
        if base:xy=np.zeros((N,90,2),'f')
        a=np.zeros((*active.shape,2),'f')
        for t in range(90):
            live=Y<0
            if not live.any():break
            enabled=np.bincount(lane[live],minlength=n)>0;use=enabled[lane]
            obs=env.actor_observations()[active]
            X[use,t]=obs[use]
            if base:
                for i in np.where(enabled)[0]:
                    xy[offset[i]:offset[i+1],t]=env.dump(i)[:sizes[i],6:8]
            center=outputs(self.actors['C'],obs[use])
            a[active]=0;a[lane[use],slot[use]]=center
            mixed=take & use & (begin<=t) & (finish>t)
            mixed &= live
            if mixed.any():
                before=a[lane[mixed],slot[mixed]]
                a[lane[mixed],slot[mixed]]=(before+delta[mixed]).clip(-1,1)
                for name,idx in teachers.items():
                    h=idx & mixed
                    if h.any():a[lane[h],slot[h]]=outputs(self.actors[name],obs[h])
                D[mixed,t]=a[lane[mixed],slot[mixed]]-before
                mask[mixed,t]=flag[mixed]
            for j,l,u,delta0 in pulses:
                if l<=t<u and live[j]:
                    prior=a[lane[j],slot[j]].copy()
                    a[lane[j],slot[j]]=(prior+delta0).clip(-1,1)
                    mask[j,t]=3
                    D[j,t]=a[lane[j],slot[j]]-prior
            A[:,t]=a[active]
            u=env.step_all_agents(a,enabled)
            R[live,t]=(u['rewards_ddr']-u['reward_terms']['goal'])[active][live]
            hit=u['events'][active];goal=u['reached'][active].astype(bool)
            E[live,t]=(2*(hit[live]>0)+goal[live]).astype('u1')
            done=live&((hit>0)|u['terminated'][active].astype(bool)|u['truncated'][active].astype(bool))
            Y[done]=np.where(hit[done]>0,hit[done],np.where(goal[done],0,3));T[done]=t+1
            self.frames+=int(enabled.sum())
        assert (Y>=0).all() and np.isfinite(X).all() and np.isfinite(A).all()
        self.count+=n;out=[]
        for i,q in enumerate(js):
            v=slice(offset[i],offset[i+1])
            end=int(T[v].max())
            r=dict(job=q,m=ids[i],scenario=scenes[i],ids=env.track_ids[i,:sizes[i]].copy(),y=Y[v].copy(),T=T[v].copy(),
                x=X[v,:end].copy(),a=A[v,:end].copy(),d=D[v,:end].copy(),event=E[v,:end].copy(),r=R[v,:end].copy(),source=mask[v,:end].copy())
            if base:r['xy']=xy[v,:end].copy()
            out.append(r)
        return out
    finally:env.close()
