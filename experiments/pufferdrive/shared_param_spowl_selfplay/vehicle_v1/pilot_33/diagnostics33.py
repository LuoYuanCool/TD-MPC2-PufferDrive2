"""CPU-only diagnostics. No policy overrides in official scores."""
from sim33 import Sim,job,model11,torch,np,HOME,J,EVAL_SEED,atom,state_from_obs,json
from functools import lru_cache
@torch.inference_mode()
def kick(ids,sign):
    e=model11.VehicleEnv(str(HOME/'maps'),len(ids),EVAL_SEED,1,map_ids=list(ids),evaluation=True,condition_mode='default',route='Global')
    try:
        i=np.arange(len(ids));s=e.targets.copy()
        x=torch.tensor(e.actor_observations()[i,s]);a=np.zeros((*e.active_mask.shape,2),'f');a[i,s,1]=sign*.075
        z=[];m=[];live=np.ones(len(ids),bool)
        for _ in range(3):
            h=e.step_all_agents(a,np.ones(len(ids),bool))
            live=live&~((h['events']>0)|h['terminated']|h['truncated'])[i,s]
            z.append(torch.tensor(e.actor_observations()[i,s]));m.append(live.copy())
        return x,torch.stack(z),np.stack(m)
    finally:e.close()
@lru_cache(1)
def common(ids):
    bags=[]
    for t in range(0,len(ids),16):
        xn,n,l=kick(ids[t:t+16],-1);xp,p,r=kick(ids[t:t+16],1)
        assert torch.equal(xn,xp)
        bags.append((xp,p,n,l&r))
    return (torch.cat([u[0] for u in bags]),torch.cat([u[1] for u in bags],1),
        torch.cat([u[2] for u in bags],1),np.concatenate([u[3] for u in bags],1))
@torch.inference_mode()
def impulse(pi,cases,k):
    x,p,n,ok=common(tuple(int(r['map_id']) for r in cases))
    a,b=state_from_obs(n),state_from_obs(p);e,f=pi.e(n),pi.e(p)
    def read(z,g):return pi.head(torch.cat((z,g),-1))[...,1]
    u=torch.stack([read(a,e),read(b,e),read(a,f),read(b,f)],-1).cpu().numpy()
    out=[]
    for h in (0,2):
        for tag in ('alive','v5'):
            ix=ok[h] if tag=='alive' else ok[h]&(state_from_obs(x).numpy()[:,2]>5)
            o,w,c,d=np.tanh(u[h,ix]).T
            motion=((w-o)+(d-c))*.5
            out.append(dict(k=k,h=h+1,group=tag,n=int(ix.sum()),response=float((o-d).mean()),motion=float(-motion.mean()),
                encoded=float((o-d+motion).mean()),opposite=float((d<o).mean()),raw=float((u[h,ix,0]-u[h,ix,3]).mean())))
    return out
def revisit(pi,k):
    # Retest both the released and withdrawn response from a fresh t=0 raw rollout.
    todo=[]
    for gap in [1000,3000,10000,30000]:
        b=k-gap
        if b<0:continue
        d=json.loads((J/f'packet/{b}.audit').read_text())
        for r in d['tests']:
            if r['reserved'] or not r['necessary'] or r['rms']<.02:continue
            pulse=d['ids'][r['idx'][1]]['delta']
            todo.append(dict(**r,gap=gap,check=k,delta=pulse))
    if not todo:return []
    sim=Sim({'C':pi})
    for b in sim.drive([job(m) for m in sorted(set(r['m'] for r in todo))]):sim.nominal[b['m']]=b
    trials=[];valid=[]
    for r in todo:
        m,i,t=r['m'],r['i'],r['t'];b=sim.nominal[m]
        assert int(b['ids'][i])==r['track']
        r['autonomous']=bool(b['y'][i]==0)
        r['comparable']=bool(r['prefix']=='pure' and b['T'][i]>=t+9)
        if r['comparable']:
            valid.append(r)
            trials.extend([job(m,'recheck',[i],t,t+3,delta=r['delta'],withdraw=q) for q in [False,True]])
    it=iter(sim.drive(trials))
    for r in valid:
        a,d=next(it),next(it);i=r['i'];b=sim.nominal[r['m']];t=r['t']
        assert np.array_equal(a['x'][:,:t+1],b['x'][:,:t+1]) and np.array_equal(a['a'][:,:t+3],d['a'][:,:t+3])
        harm=any((u==0 and v!=0) or (u in (0,3) and v in (1,2)) for u,v in zip(b['y'],a['y']))
        r.update(changed_now=bool((abs(a['d'][i])>1e-6).any()),normal=int(a['y'][i]),off=int(d['y'][i]),harm=bool(harm),full=bool(a['T'][i]>=t+9))
    return todo
def extra(k,pi,h,cases):
    dst=J/f'diagnosis/check_{k}.json'
    if dst.is_file():return
    checks=impulse(pi,cases,k) if k%10000==0 or k in [1000,5000,25000,56000,58000,64000,98000,155000] else []
    atom(dst,dict(k=k,actor=h,impulse=checks,response=revisit(pi,k)),True)
