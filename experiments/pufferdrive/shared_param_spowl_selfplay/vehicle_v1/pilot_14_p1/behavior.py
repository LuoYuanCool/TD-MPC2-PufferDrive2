"""Pilot14-P1. One local window, deterministic continuation, no learner calls."""
import argparse, os, time
p=argparse.ArgumentParser()
p.add_argument('model')
p.add_argument('mode',choices=['smoke','womd','holdout','self','selftest'])
p.add_argument('--batch',type=int,default=128)
args=p.parse_args()
SELF=args.mode.startswith('self')
os.environ['P11_WOMD']='0' if SELF else '1'
from frozen import *
name=args.model
folder=OUT/args.mode
folder.mkdir(exist_ok=True)
def read(path):
    with path.open() as f:return list(csv.DictReader(f))
def group(r):
    return 'long' if float(r['initial_distance'])>=100 else 'turn' if abs(float(r['bearing_deg']))>=25 else 'small'
def key(r):
    return int(r['map_id']),r['scenario_id'],int(r['track_id'])

def heldout(dev):
    # Unopened by the two 300k runs. Exclude P0 probes, historical correction
    # examples used for timing, and all external scenarios by scenario identity.
    import sys
    sys.path.insert(0,str(V/'pilot_14'))
    from calibrate import cohorts
    skip={r['scenario_id'] for r in read(V/'pilot_14/out/D300/holdout/A.csv')+read(I/'holdout/ids.csv')}
    skip_id={int(r['map_id']) for r in read(ROOT/'inputs/steer.csv')}
    c={r['scenario_id'] for r in cohorts(V/'pilot_13','C300',dev)[1][544:]}
    d=cohorts(V/'pilot_13','D300',dev)[1][544:]
    pool=sorted([r for r in d if r['scenario_id'] in c-skip and int(r['map_id']) not in skip_id],key=key)
    return [dict(pool[j]) for j in np.random.default_rng(14102).choice(len(pool),256,replace=False)]

# tuple: start, length, intervention, held axes, scaled axes, factor
def plans():
    holds=[(0,h,a,i,0,1.) for h in (3,6,10) for i,a in [(3,'B'),(1,'C'),(2,'D')]]
    if SELF or args.mode=='holdout':
        return holds+[(0,6,'Es150',0,2,1.5),(0,6,'Fs150',2,2,1.5)]
    if args.mode=='smoke':
        return [(0,1,a,i,0,1.) for i,a in [(3,'B'),(1,'C'),(2,'D')]]+holds+[(0,6,'Es150',0,2,1.5),(10,6,'D',2,0,1.),(0,6,'Fs50',2,2,.5)]
    if name=='P350':return holds
    if name in ['I910','I911']:
        return holds+[(0,6,k+'s'+str(int(100*f)),i,2,f) for k,i in [('E',0),('F',2)] for f in [.5,1.5]]
    result=holds+[(t,h,a,i,0,1.) for t in (10,20,40) for h in (3,6) for a,i in [('B',3),('C',1),('D',2)]]
    for j,x in [(1,'a'),(2,'s'),(3,'b')]:
        for k,i in [('E',0),('F',j)]:
            for h in (3,6):
                for f in (.5,1.5,-1.) if k=='E' else (.5,1.5):
                    result.append((0,h,k+x+str(int(f*100)),i,j,f))
        for f in (1.5,-1.):
            result.append((0,1,'E'+x+str(int(100*f)),0,j,f))
    if name in ('D300','I909'):
        for f in (.75,1.25):
            result += [(0,6,k+'s'+str(int(f*100)),i,2,f) for k,i in [('E',0),('F',2)]]
        result.extend([(0,h,'freq',3,0,1.) for h in (3,6)])
    return result

def simulate(rows,config=None,base=None,ix=None):
    n=len(rows)
    e=environment(rows,directory)
    v=np.arange(n)
    active=e.active_mask.astype(bool)
    slot=e.targets.astype(int)
    assert active[v,slot].all() and (SELF or (slot==0).all())
    live=np.ones(n,bool)
    y=np.full(n,-1)
    end=np.zeros(n,int)
    full=end.copy()
    act=np.zeros((n,90,2),np.float32)
    reward=np.zeros((n,90),np.float32)
    dist=np.zeros(n)
    state=np.full((n,91,5),np.nan,np.float32)
    if not SELF:state[:,0]=e.motion()
    is_base=base is None
    if is_base:
        xy=e.obs_all[v,slot,:2].astype(float)
        for r,b,d in zip(rows,np.degrees(np.arctan2(xy[:,1],xy[:,0])),e.init_distances[v,slot]):
            if 'bearing_deg' in r:assert abs(float(r['bearing_deg'])-b)<1e-4
            r.update(bearing_deg=b,initial_distance=d)
    starts={}
    different=np.zeros(n,bool)
    clipped=np.zeros((n,2),int)
    delta=np.zeros((n,2))
    if is_base:
        t0=h=np.zeros(n,int)
        arms=['A']*n
    else:
        t0,h,arms,hold,scale,factor=map(np.array,zip(*config))
        fix=(hold[:,None]&np.array([1,2]))>0
        mult=np.where((scale[:,None]&np.array([1,2]))>0,factor[:,None],1.).astype('f')
        init=base['a'][ix,t0]
    try:
        for t in range(90):
            if not live.any():break
            obs=e.actor_observations()
            ego=obs[v,slot]
            if is_base and t in (0,10,20,40):starts[t]=obs.copy() if SELF else ego.copy()
            a=np.zeros((*active.shape,2),np.float32)
            if SELF:
                other=live[:,None]&active
                other[v,slot]=False
                if other.any():
                    # Fixed row count keeps the background Actor's FP32 kernels
                    # identical when the number of still live vehicles changes.
                    x=obs[other]
                    fixed=np.pad(x,((0,(-len(x))%512),(0,0)))
                    a[other]=np.concatenate([policy(bg,b) for b in np.split(fixed,len(fixed)//512)])[:len(x)]
            if is_base:
                for on in (live&(y<0),live&(y>=0)):
                    if on.any():act[on,t]=policy(ag,ego[on])
            else:
                begin=t0==t
                if begin.any():
                    assert live[begin].all()
                    np.testing.assert_array_equal((obs if SELF else ego)[begin],base['x'][t][ix[begin]])
                act[:,t]=base['a'][ix,t]
                alt=live&different
                if alt.any():act[alt,t]=policy(ag,ego[alt])
                local=live&(y<0)&(t>=t0)&(t<t0+h)
                if local.any():
                    raw=act[local,t]
                    nom=np.where(fix[local],init[local],raw)*mult[local]
                    cmd=nom.clip(-1,1)
                    clipped[local]+=cmd!=nom
                    delta[local]+=np.abs(cmd-raw)
                    different[local]|=(cmd!=raw).any(1)
                    act[local,t]=cmd
                freq=live&(y<0)&(arms=='freq')&(t>=h)&(t%h!=0)
                if freq.any():
                    different[freq]|=(act[freq,t]!=act[freq,t-1]).any(1)
                    act[freq,t]=act[freq,t-1]
            act[~live,t]=0
            a[v,slot]=act[:,t]
            o=e.step_all_agents(a,live)
            hit=o['events'][v,slot]
            reached=o['reached'][v,slot].astype(bool)
            stop=reached|o['time_limit'][v,slot]
            assert np.array_equal(stop[live],(o['terminated']|o['truncated'])[v,slot][live])
            rr=(o['rewards_ddr']-o['reward_terms']['goal'])[v,slot]
            reward[live,t]=rr[live]
            if not SELF:state[live,t+1]=o['motion'][live]
            done=live&(y<0)&(stop|(hit>0))
            y[done]=np.where(hit>0,hit,np.where(reached,0,3))[done]
            end[done]=t+1
            dist[done]=o['kinematics']['goal_distance_m'][v,slot][done]
            if SELF:stop=done
            full[live&stop]=t+1
            live&=~stop
        assert not live.any() and (end>t0).all() and np.isfinite(act).all() and np.abs(act).max()<=1
    finally:e.close()
    if not is_base:
        same=~different
        for a0,b0 in [(y,base['y']),(end,base['end']),(full,base['full']),(reward,base['r'])]:
            np.testing.assert_array_equal(a0[same],b0[ix[same]])
    else:init=act[:,0]
    records=[]
    for j,r in enumerate(rows):
        t=int(t0[j]);k=int(h[j]);q=min(t+k,end[j])
        rr=reward[j,t:];disc=.95**np.arange(len(rr))
        item=dict(model=name,map_id=r['map_id'],scenario_id=r['scenario_id'],track_id=r['track_id'],group=group(r),
           t=t,h=k,arm=arms[j],y=y[j],end=end[j],full=full[j],dist=dist[j],changed=int(different[j]),
           R=disc@rr,Rcut=disc[:end[j]-t]@rr[:end[j]-t],executed=q-t,early=int(q<t+k),
           a0=init[j,0],s0=init[j,1],clip_a=clipped[j,0],clip_s=clipped[j,1],
           change_a=delta[j,0],change_s=delta[j,1],sum_a=act[j,t:q,0].sum(),sum_s=act[j,t:q,1].sum())
        if not SELF:
            z=state[j,t:q+1]
            dp=np.linalg.norm(z[-1,:2]-z[0,:2])
            item.update(dv=np.linalg.norm(z[-1,2:4])-np.linalg.norm(z[0,2:4]),yaw=np.degrees(np.unwrap(z[:,4])[-1]-z[0,4]),displacement=dp)
            if not is_base:
                ref=base['state'][ix[j],t:min(q,base['end'][ix[j]])+1,:2]
                gap=np.linalg.norm(z[:len(ref),:2]-ref,axis=1)
                item.update(traj_last=gap[-1],traj_max=gap.max())
        records.append(item)
    return dict(a=act,r=reward,x=starts,end=end,full=full,y=y,records=records,state=state)

def main():
    global directory,ag,bg
    start=time.monotonic()
    directory,dev=scenarios('dev')
    ag=get_model(name)
    bg=(ag if name=='D300' else get_model('D300')) if SELF else None
    geo=reference('D300')
    expected={key(r):r for r in reference(name)}
    assert list(map(key,geo))==list(map(key,dev))==list(expected)
    rng=np.random.default_rng(14101)
    use=[i for i,r in enumerate(geo) if group(r)=='turn']
    for g in ['long','small']:
        use+=rng.choice([i for i,r in enumerate(geo) if group(r)==g],48,replace=False).tolist()
    assert len(use)==256 and len(set(use))==256
    if args.mode=='holdout':
        geo=heldout(dev)
        use=list(range(len(geo)))
    if SELF or args.mode=='smoke':
        geo=[geo[i] for i in (use[:6]+use[160:161]+use[-1:] if args.mode!='self' else use[:160])]
        use=list(range(len(geo)))
    chunks=[]
    size=16 if SELF else 48
    for i in range(0,len(geo),size):
        rr=geo[i:i+size]
        block=simulate(rr)
        if args.mode in ['womd','smoke']:
            for j,r in enumerate(rr):
                old=expected[key(r)]
                assert (int(old['outcome']),int(old['steps']))==(block['y'][j],block['end'][j]),(r,old,block['records'][j])
        chunks.append(block)
    base={k:np.concatenate([d[k] for d in chunks]) for k in ['a','r','state','end','full','y']}
    base['x']={t:np.concatenate([d['x'][t] for d in chunks]) for t in (0,10,20,40)}
    records=sum([d['records'] for d in chunks],[])
    print('baseline',name,len(geo),np.bincount(base['y'],minlength=4),time.monotonic()-start,flush=True)
    job=[(i,c) for i in use for c in plans() if c[0]<base['end'][i]]
    parts=[base]
    for i in range(0,len(job),args.batch):
        selected,configs=zip(*job[i:i+args.batch])
        b=simulate([geo[j] for j in selected],configs,base,np.array(selected))
        records+=b['records']
        parts.append(b)
        if i%(args.batch*10)==0:print('branches',i+len(selected),'/',len(job),round(time.monotonic()-start,2),flush=True)
    path=folder/name
    np.savez(path.with_suffix('.npz'),**{k:np.concatenate([b[k] for b in parts]) for k in ['a','r','state']})
    with path.with_suffix('.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=records[-1].keys())
        w.writeheader();w.writerows(records)
    print('complete',name,len(records),time.monotonic()-start,torch.cuda.max_memory_allocated(),flush=True)
if __name__=='__main__':main()
