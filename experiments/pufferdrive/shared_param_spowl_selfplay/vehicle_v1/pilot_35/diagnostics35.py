"""CPU-only diagnostics. No policy overrides in official scores."""
from sim35 import Sim,job,model11,torch,np,HOME,J,EVAL_SEED,atom,state_from_obs,json
from functools import lru_cache
@torch.inference_mode()
def kick(ids,sign,axis):
    e=model11.VehicleEnv(str(HOME/'maps'),len(ids),EVAL_SEED,1,map_ids=list(ids),evaluation=True,condition_mode='default',route='Global')
    try:
        i=np.arange(len(ids));s=e.targets.copy()
        x=torch.tensor(e.actor_observations()[i,s]);a=np.zeros((*e.active_mask.shape,2),'f');a[i,s,axis]=sign*(.45 if axis==0 else .075)
        z=[];m=[];live=np.ones(len(ids),bool)
        for _ in range(3):
            h=e.step_all_agents(a,np.ones(len(ids),bool))
            live=live&~((h['events']>0)|h['terminated']|h['truncated'])[i,s]
            z.append(torch.tensor(e.actor_observations()[i,s]));m.append(live.copy())
        return x,torch.stack(z),np.stack(m)
    finally:e.close()
@lru_cache(1)
def common(ids,axis):
    bags=[]
    for t in range(0,len(ids),16):
        xn,n,l=kick(ids[t:t+16],-1,axis);xp,p,r=kick(ids[t:t+16],1,axis)
        assert torch.equal(xn,xp)
        bags.append((xp,p,n,l&r))
    return (torch.cat([u[0] for u in bags]),torch.cat([u[1] for u in bags],1),
        torch.cat([u[2] for u in bags],1),np.concatenate([u[3] for u in bags],1))
@torch.inference_mode()
def impulse(pi,cases,k,axis):
    x,p,n,ok=common(tuple(int(r['map_id']) for r in cases),axis)
    a,b=state_from_obs(n),state_from_obs(p);e,f=pi.e(n),pi.e(p)
    def read(z,g):return pi.head(torch.cat((z,g),-1))[...,axis]
    u=torch.stack([read(a,e),read(b,e),read(a,f),read(b,f)],-1).cpu().numpy()
    out=[]
    for h in (0,2):
        for tag in ('alive','v5'):
            ix=ok[h] if tag=='alive' else ok[h]&(state_from_obs(x).numpy()[:,2]>5)
            o,w,c,d=np.tanh(u[h,ix]).T
            motion=((w-o)+(d-c))*.5
            out.append(dict(k=k,axis=axis,h=h+1,group=tag,n=int(ix.sum()),response=float((o-d).mean()),motion=float(-motion.mean()),
                encoded=float((o-d+motion).mean()),opposite=float((d<o).mean()),raw=float((u[h,ix,0]-u[h,ix,3]).mean())))
    return out

def extra(k,pi,h,cases):
    out=dict(k=k,actor=h,impulse=impulse(pi,cases,k,0)+impulse(pi,cases,k,1))
    atom(J/f'diagnosis/check_{k}.json',out,True)
