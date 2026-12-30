"""Pilot17-D WOMD collection. Run in a process separate from self-play.

shard k parts : reproduce the training split of Pilot08 from this run's EMA
pack          : prepare immutable warm examples and G/I collection plans
round j       : collect before correction update block j (0..8)
final         : measure the last Actor over the same training maps
"""
import csv
import os
import sys
from itertools import product
from pathlib import Path
from time import monotonic
import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
V = ROOT.parent
ROOT = ROOT / os.environ.get('P20_CORR','')
OUT = ROOT/'correction'
EMA = ROOT/'pilot_05_ego/R0-LR/checkpoints/inference-ema-00350000.pt'
os.environ['P11_WOMD'] = '1'
sys.path[:0] = [str(V/'pilot_09_policy_keep'),str(V/'pilot_11')]
# sim09 and fit10 load their old checkpoints on import. Reuse only the
# stateless math and the existing read-only WOMD bridge.
from core09 import pi, lin, ln, digest, save, table, dump, get, load
import model11
import mixed_env as me
from common_sp import EVAL_SEED,enforce_strict_fp32
model11.env._private_bridge.__globals__['BUILD'] = ROOT/'cache'
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

MAN = V/'manifests'
TROOT = load(MAN/'train.json')['map_dir']
with (MAN/'train.csv').open() as f:
    roster = {int(r['map_id']):r for r in csv.DictReader(f)
              if r['is_sdc']=='True' and r['starts_inside_goal_radius']=='False'}
permutation = np.random.default_rng(808).permutation(sorted(roster))
dev,train = permutation[:768].tolist(),permutation[768:].tolist()
assert len(train)==7953 and len(set(r['scenario_id'] for r in roster.values()))==len(roster)
for cohort in ('fixed','independent','fresh'):
    assert not {r['scenario_id'] for r in roster.values()}.intersection(
        r['scenario_id'] for r in load(MAN/f'{cohort}.json')['scenes'])


def environment(rows,directory):
    env = model11.VehicleEnv(directory,len(rows),EVAL_SEED,2 if device=='cuda' else 1,
                  map_ids=[int(r['map_id']) for r in rows],evaluation=True,
                  condition_mode='default',route='Global')
    for j,r in enumerate(rows):
        who = env.slot_identity(j,0)
        assert (who['scenario_id'],who['track_id'])==(r['scenario_id'],int(r['track_id']))
    return env


def install(state,driver):
    global net,m
    prefix = '_encoder.state.physical.'
    m = {k:v.to(device) for k,v in state.items() if k.startswith(('_encoder.','_pi.'))}
    net = me.continuous_ppo.TanhDrive(driver,**me.NATIVE_CONFIG['policy'])
    del net.actor,net.value_fn,net.log_std
    net.load_state_dict({k[len(prefix):]:v for k,v in m.items()
                         if k.startswith(prefix) and not k.startswith(prefix+'projection.')})
    net.to(device).eval().requires_grad_(False)
    return m


def load_policy(ema=EMA,where='cpu'):
    """Use this run's EMA. An independent evaluation process may supply its reference EMA."""
    global device,m
    device = where
    ck = get(ema)
    assert ck['gradient_updates']==350000 and ck['variant']=='ema'
    if device=='cuda':
        # Pilot08 used the native model, including its exact GPU operation order.
        ag,_,_=model11.create_agent(ck['native_layout'], dict(seed=1,awm=False,gru=False),compile_flag=False)
        ag.load(ck)
        ag.scale.load_state_dict(ck['scale'])
        m=ag.model.eval()
        return m
    env = environment([roster[train[0]]],TROOT)
    try:
        return install(ck['model'],env.envs[0])
    finally:
        env.close()


@torch.inference_mode()
def encode(obs):
    # Exactly the sim09 frozen encoder. No previous feature cache is imported.
    x = torch.as_tensor(obs,device=device)
    v = net.encode_observations(x[:,:1121])
    key = '_encoder.state.physical.projection'
    phys = ln(lin(v,m,key),m,key).view(-1,64,8).softmax(-1).view(-1,512)
    ctx = torch.cat(((x[:,1121:1124]-1.)/m['_encoder.state.half_range'],x[:,-1:]),1)
    key = '_encoder.state.behavior.'
    b = lin(F.mish(lin(ctx,m,key+'0')),m,key+'2')
    return torch.cat((phys,b,x[:,-2:-1]),1)


def embed(obs):
    return torch.cat([encode(x).cpu() for x in obs.split(256)])


def state(v):
    x,y,vx,vy,yaw = v.T
    speed = np.copysign(np.sqrt(vx*vx+vy*vy),vx*np.cos(yaw)+vy*np.sin(yaw))
    return np.column_stack((x,y,speed,yaw))


@torch.inference_mode()
def rollout(rows,directory,w,forced=None,release=None,record=False):
    """No forced action and no release means a fully autonomous run."""
    n = len(rows)
    env = environment(rows,directory)
    live = np.ones(n,bool)
    y = np.full(n,-1,int)
    end = np.zeros(n,int)
    if record:
        xs = np.zeros((n,90,1126),np.float32)
        actions = np.zeros((n,90,2),np.float32)
        motion = np.zeros((n,91,4),np.float32)
        motion[:,0] = state(env.motion())
    try:
        for t in range(90):
            if not live.any():break
            x = env.actor_observations()[:,0]
            a = np.zeros((n,env.cap,2),np.float32)
            free = live.copy()
            if forced is not None:
                tape,begin,stop = forced
                on = live&(begin<=t)&(t<stop)
                a[on,0] = tape[on,t]
                free[on] = False
            if release is not None:
                one = free&(t==release)
                if one.any():a[one,0] = pi(encode(x[one]),m).cpu().numpy()
                free[one] = False
            if free.any():
                if device=='cuda':
                    z=w.encode(torch.as_tensor(x[free],device=device),None)
                    a[free,0]=w._pi(z).chunk(2,-1)[0].tanh().cpu().numpy()
                else:
                    a[free,0] = pi(encode(x[free]),w).cpu().numpy()
            if record:
                xs[live,t] = x[live]
                actions[live,t] = a[live,0]
            out = env.step_all_agents(a,live)
            if record:motion[live,t+1] = state(out['motion'][live])
            hit = out['events'][:,0]
            done = live&((hit>0)|out['terminated'][:,0].astype(bool)|out['truncated'][:,0].astype(bool))
            y[done] = np.where(hit[done]>0,hit[done],np.where(out['reached'][done,0],0,3))
            end[done] = t+1
            live &= ~done
        assert (y>=0).all()
        if record:
            return dict(y=y,end=end,x=xs,a=actions,motion=motion)
        return y,end
    finally:
        env.close()


def drive(ids,w,**kwargs):
    return rollout([roster[i] for i in ids],TROOT,w,**kwargs)


def segment(u,k,i,l,r,release=None):
    """A single verified trajectory slice [l,r), with its own transition boundaries.
    role 0 autonomous, 1 forced, 2 single EMA release. Terminal speed is masked by the loss.
    """
    end = int(u['end'][k])
    assert u['y'][k]==0 and 0<=l<r<=end
    x = u['x'][k,l:r]
    motion = u['motion'][k,l:r+1]
    np.testing.assert_allclose(x[:,2]*100,motion[:-1,2],atol=1e-5)
    t = np.arange(l,r)
    # The full action tape allows exact replay of the prefix and autonomous
    # suffix without making either part of the supervised demonstration.
    role = np.full(90,-1,np.int8)
    role[:end] = 0
    if release is not None:
        role[l:min(end,release)] = 1
        if release<end:role[release] = 2
    return dict(mid=int(i),scenario_id=roster[i]['scenario_id'],track_id=int(roster[i]['track_id']),
                start=int(l),end=end,n=len(t),release=int(release) if release is not None else -1,
                x=torch.from_numpy(x.copy()),a=torch.from_numpy(u['a'][k,l:r].copy()),
                motion=torch.from_numpy(np.stack((motion[:-1],motion[1:]),1)),
                length=torch.from_numpy(x[:,4]*30),terminal=torch.from_numpy(t+1==end),
                role=torch.from_numpy(role[l:r].copy()),tape=torch.from_numpy(u['a'][k].copy()),
                tape_role=torch.from_numpy(role))


def pack_segments(data):
    if not data:
        return dict(z=torch.empty(0,544),a=torch.empty(0,2),n=torch.empty(0,dtype=torch.long),
                    mid=torch.empty(0,dtype=torch.long))
    d = {k:torch.cat([row[k] for row in data]) for k in ['x','a','motion','length','terminal','role']}
    for k in ('tape','tape_role'):
        d[k] = torch.stack([row[k] for row in data])
    d.update({k:torch.tensor([row[k] for row in data]) for k in ['mid','track_id','n','start','end','release']})
    d['scenario_id'] = [row['scenario_id'] for row in data]
    d['z'] = embed(d['x'])
    return d


def result(u,k,i,base=None):
    x = u['x'][k,0]
    y = int(u['y'][k])
    end = int(u['end'][k])
    speeds = u['x'][k,:end,2]*100
    return dict(map_id=int(i),scenario_id=roster[i]['scenario_id'],track_id=int(roster[i]['track_id']),
                initial_distance=float(roster[i]['initial_distance']),
                bearing_deg=float(np.degrees(np.arctan2(x[1],x[0]))),v0=abs(float(x[2]*100)),signed_v0=float(x[2]*100),
                orig=y if base is None else base[i],y=y,end=end,kind='',before=y,tried=0,selected=0,t=-1,length=0,
                reverse=int((speeds<-.1).sum()),slow=int((abs(speeds)<2).sum()),
                stalled=int((abs(speeds)<.1).sum()),last_speed=float(speeds[-1]))


def trace(u,ids):
    # end valid controls, end+1 poses. No 1126-wide observations here.
    return dict(mid=torch.tensor(ids),**{k:torch.from_numpy(u[k]) for k in ('a','motion','end','y')})


def save_trace(stem,chunks,source):
    block = {k:torch.cat([q[k] for q in chunks]) for k in chunks[0]}
    assert sorted(block['mid'].tolist())==sorted(train)
    save(OUT/'traces'/f'{stem}.pt',dict(source=source,**block))


K = (1,3,4,6,7,9,10)
EDGES = [(0,3),(3,6),(4,7),(6,9),(7,10),(0,1),(3,4),(6,7),(9,10)]
GRID = list(product([-1.,0.,1.],repeat=2))


def branch08(jobs):
    blocks = []
    ids = []
    tape = np.zeros((85*len(jobs),90,2),np.float32)
    lens = np.r_[0,np.tile(K,12)]
    stop = np.empty(len(tape),int)
    for i,t,base in jobs:
        b = len(ids)
        actions = np.vstack((GRID,np.random.default_rng(800000+i).uniform(-1,1,(3,2)))).astype('f')
        blocks.append((i,t,b,actions))
        tape[b:b+85,:t] = base[:t]
        tape[b+1:b+85,t:t+10] = np.repeat(actions,7,axis=0)[:,None]
        stop[b:b+85] = t+lens
        ids += [i]*85
    u = drive(ids,m,forced=(tape,stop*0,stop),record=True)
    y,end = u['y'],u['end']
    demos,acts,branches = [],{},[]
    for i,t,b,actions in blocks:
        branches.append(dict(map_id=i,start=t,y=y[b:b+85].tolist(),end=end[b:b+85].tolist()))
        wins = np.flatnonzero(y[b+1:b+85]==0)+b+1
        if not len(wins) or y[b]==0:continue
        j = min(wins,key=lambda k:(lens[k-b],end[k]))
        r = min(end[j],stop[j]+1)
        demos.append(segment(u,j,i,t,r,stop[j]))
        # Reconstruct select09's successful pair set, including its live and
        # no-op tests; the pair observation matrix itself is never used by I.
        ref = dict(zip(K,np.arange(b+1,b+85).reshape(12,7).T))
        ref[0] = np.full(12,b)
        options = set()
        for left,right in EDGES:
            a,c = ref[left],ref[right]
            ok = (end[a]>t+left)&(end[c]>t+left)&(y[c]==0)
            if right-left==1:
                ok &= np.max(abs(actions-u['a'][a,t+left]),axis=1)>=1.e-5
            options.update((right,float(v[0]),float(v[1])) for v in actions[ok])
        a = tuple(float(v) for v in u['a'][j,t])
        first = (r-t-1,*a)
        if first not in options:first = (r-t,*a)
        if first not in options and end[j]<=stop[j]:
            # The final forced tick may precede the nominal plan end. select09
            # inferred d from the frame count; we also know the actual branch.
            first = (int(lens[j-b]),*a)
            print('early terminal: recorded nominal duration',i,t,r-t,first[0])
        options.remove(first)
        others = sorted(options)
        np.random.default_rng(9000+i).shuffle(others)
        acts[i] = [int(t),[list(map(float,z)) for z in [first]+others[:3]]]
    return demos,acts,branches


def shard(k,parts,parent_id):
    start = monotonic()
    for b in range(8+k,91,parts):
        path = OUT/f'base{b:03d}.pt'
        if path.exists():
            assert get(path)['parent_id']==parent_id
            continue
        ids = permutation[b*96:b*96+96].tolist()
        u = drive(ids,m,record=True)
        rows = [result(u,j,i) for j,i in enumerate(ids)]
        jobs = []
        for j,i in enumerate(ids):
            rng = np.random.default_rng(708000+i)
            if not u['y'][j] and rng.random()>=.0625:continue
            t = int(rng.choice([0,0,0,5,10,20]))
            jobs.append((i,t if t<u['end'][j] else 0,u['a'][j]))
        demos,acts,branches = [],{},[]
        for j in range(0,len(jobs),2):
            selected,options,labels = branch08(jobs[j:j+2])
            demos += selected
            acts.update(options)
            branches += labels
        good = np.flatnonzero(u['y']==0)
        at = (u['end'][good,None]*np.arange(8)/8).astype(int)
        save(path,dict(rows=rows,acts=acts,demos=demos,branches=branches,parent_id=parent_id,trace=trace(u,ids),
            ref_x=torch.from_numpy(u['x'][good[:,None],at].reshape(-1,1126)),
            ref_a=torch.from_numpy(u['a'][good[:,None],at].reshape(-1,2))))
        print('08',b,len(good),len(jobs),len(demos),round(monotonic()-start,1))


def schedule(acts,good,failed):
    rng = np.random.default_rng(909)
    repair = rng.permutation(sorted(acts)).tolist()
    probe = rng.choice(good,size=768,replace=False).tolist()
    rest = np.random.default_rng(1909).permutation(np.setdiff1d(good,probe))
    rounds = [dict(repair=a.tolist(),explore=[],probe=probe[256*j:256*(j+1)]+b.tolist())
              for j,(a,b) in enumerate(zip(np.array_split(repair,3),np.array_split(rest,3)))]
    # I explores the complement of the original repair maps, not the set of
    # failures observed during a particular later round.
    unseen = np.setdiff1d(failed,repair)
    probes = np.array_split(np.random.default_rng(2909).permutation(good),6)
    for cycle in range(2):
        rng = np.random.default_rng([909,100,cycle])
        a = np.array_split(rng.permutation(repair),3)
        b = np.array_split(rng.permutation(unseen),3)
        for j in range(3):
            rounds.append(dict(repair=a[j].tolist(),explore=b[j].tolist(),probe=probes[3*cycle+j].tolist()))
    return rounds


def pack(parent_id):
    parts = [get(OUT/f'base{b:03d}.pt') for b in range(8,91)]
    assert all(p['parent_id']==parent_id for p in parts)
    rows = [r for p in parts for r in p['rows']]
    assert [r['map_id'] for r in rows]==train
    base = {r['map_id']:r['y'] for r in rows}
    good = [i for i,y in base.items() if y==0]
    failed = [i for i,y in base.items() if y]
    demos = [r for p in parts for r in p['demos']]
    acts = {i:a for p in parts for i,a in p['acts'].items()}
    assert set(acts)=={d['mid'] for d in demos}
    training = pack_segments(demos)
    ref = embed(torch.cat([p['ref_x'] for p in parts]))
    target = torch.cat([p['ref_a'] for p in parts])
    error = (torch.cat([pi(x,m) for x in ref.split(512)])-target).abs()
    # Cross-device FP32 parity between 08 simulation and 09 training.
    assert float(error.mean())<1.e-4 and float(error.max())<.01
    rounds = schedule(acts,good,failed)
    table(OUT/'base.csv',rows)
    save_trace('base',[p['trace'] for p in parts],parent_id)
    dump(OUT/'plan.json',dict(parent_id=parent_id,rounds=rounds,acts=acts,train=train,dev=dev))
    save(OUT/'cache.pt',dict(parent_id=parent_id,demo=training['z'],act=training['a'],
         demo_mid=training['mid'].repeat_interleave(training['n']),ref=ref,ref_act=target,
         ref_mid=torch.tensor(good).repeat_interleave(8),base=base,warm_demo=training))
    print('cache',len(good),len(failed),len(demos),len(ref),len(training['a']),
          'parity mean and max',float(error.mean()),float(error.max()))


def autonomous(w,plan,base,history,j,source):
    """Collect each train scene once. Reuse this exact outcome for the query and probe checks."""
    rows,new,traces = {},[],[]
    extra = set(train)
    order = []
    for kind in ('repair','explore','probe'):
        planned = plan.get(kind,[])
        assert set(planned)<=set(train)
        # If a fresh branch control changes the class of a base success
        # under a different batch size, reuse its one unassisted run.
        ids = [i for i in planned if i in extra]
        extra.difference_update(ids)
        order.append((kind,ids))
    order.append(('',[i for i in train if i in extra]))
    for kind,ids in order:
        for start in range(0,len(ids),40):
            group = ids[start:start+40]
            u = drive(group,w,record=True)
            traces.append(trace(u,group))
            for k,i in enumerate(group):
                row = result(u,k,i,base)
                row['kind'] = kind
                rows[i] = row
                if base[i] and row['y']==0 and i not in history:
                    new.append(segment(u,k,i,0,row['end']))
    assert len(rows)==len(train)
    save_trace(f'auto{j}',traces,source)
    return rows,new


def intervene(w,ids,plans,rows):
    demos,cost = [],0
    for rank in range(max((len(plans[i]) for i in ids),default=0)):
        todo = [i for i in ids if not rows[i]['selected'] and rank<len(plans[i])]
        for j in range(0,len(todo),40):
            group = todo[j:j+40]
            tape = np.zeros((len(group),90,2),np.float32)
            begin = np.empty(len(group),int)
            stop = np.empty_like(begin)
            for k,i in enumerate(group):
                l,r,a = plans[i][rank]
                begin[k],stop[k] = l,r
                tape[k,l:r] = a
            u = drive(group,w,forced=(tape,begin,stop),release=stop,record=True)
            cost += int(u['end'].sum())
            for k,i in enumerate(group):
                row = rows[i]
                row['tried'] += 1
                if u['y'][k]:continue
                l = begin[k]
                r = min(stop[k]+1,u['end'][k])
                demos.append(segment(u,k,i,l,r,stop[k]))
                row.update(selected=rank+1,t=int(l),length=int(r-l))
    return demos,cost


def query(w,plan,acts,rows,j):
    jobs = {}
    for i in plan['repair']:
        start,choices = acts[str(i)]
        r = rows[i]
        t = min(start,max(0,r['end']-3))
        r['t'] = t
        if r['y']:
            jobs[i] = [(t,t+int(d),(x,y)) for d,x,y in choices]
    demos,cost = intervene(w,list(jobs),jobs,rows)
    explore = plan['explore']
    for start in range(0,len(explore),40):
        jobs = {}
        for i in explore[start:start+40]:
            r = rows[i]
            if not r['y']:continue
            rng = np.random.default_rng([909,i,(j-3)//3])
            times = rng.permutation([0,r['end']//3,max(0,r['end']-12)])
            jobs[i] = [(int(t),min(90,int(t)+d),rng.uniform(-1,1,2))
                       for k,d in enumerate((3,6,10,15)) for t in np.roll(times,k)]
        more,steps = intervene(w,list(jobs),jobs,rows)
        demos += more
        cost += steps
    return demos,cost


def critical(w,ids,rows):
    bad = [i for i in ids if rows[i]['y']]
    items,lost,cost = [],[],0
    for start in range(0,len(bad),40):
        group = bad[start:start+40]
        u = drive(group,m,record=True)
        cost += int(u['end'].sum())
        valid = np.flatnonzero(u['y']==0)
        if not len(valid):continue
        group = [group[k] for k in valid]
        hi = u['end'][valid].copy()
        lo = np.zeros_like(hi)
        tape = u['a'][valid]
        for _ in range(3):
            cut = (lo+hi)//2
            y,end = drive(group,w,forced=(tape,lo*0,cut))
            cost += int(end.sum())
            hi = np.where(y==0,cut,hi)
            lo = np.where(y!=0,cut,lo)
        for i,k,l,r in zip(group,valid,lo,hi):
            items.append(segment(u,k,i,l,r))
            lost.append(dict(map_id=i,failed_handoff=int(l),safe_handoff=int(r)))
    return items,lost,cost


def collect(j,parent_id):
    start = monotonic()
    path = OUT/('warm.pt' if not j else f'round{j}.pt')
    ck = get(path)
    assert ck['parent_id']==parent_id and ck['step']==(1+j)*256
    source = digest(path)
    data = OUT/f'data{j}.pt'
    if data.exists():
        assert get(data)['source']==source
        print('already collected',j,source)
        return
    agenda = load(OUT/'plan.json')
    cache = get(OUT/'cache.pt')
    assert cache['parent_id']==parent_id==agenda['parent_id'] and agenda['train']==train
    base = cache['base']
    plan = agenda['rounds'][j] if j<9 else {}
    history,demo_maps = set(),set(cache['warm_demo']['mid'].tolist())
    for k in range(j):
        prior = get(OUT/f'data{k}.pt')
        seen = set(prior['new']['mid'].tolist())
        assert not history.intersection(seen) and all(base[i]!=0 for i in seen)
        history.update(seen)
        demo_maps.update(prior['demo']['mid'].tolist())
    w = ck['head']
    rows,new = autonomous(w,plan,base,history,j,source)
    print('autonomous',j,len(rows),'first wins',len(new),'seconds',round(monotonic()-start,1))
    if j<9:
        demos,steps = query(w,plan,agenda['acts'],rows,j)
        priority,lost,psteps = critical(w,plan['probe'],rows)
    else:
        demos,steps,priority,lost,psteps = [],0,[],[],0
    picked = {d['mid'] for d in demos}
    demo_maps.update(picked)
    acquired = {d['mid'] for d in new}
    if j:
        with (OUT/f'auto{j-1}.csv').open() as f:
            before = {int(r['map_id']):int(r['y']) for r in csv.DictReader(f)}
    else:before = base
    for i,row in rows.items():
        row.update(first_auto=int(i in acquired),past_auto=int(i in history),
                   recovered=int(i in history and before[i]!=0 and row['y']==0),
                   base_recovered=int(base[i]==0 and before[i]!=0 and row['y']==0),
                   ever_demo=int(i in demo_maps))
    statuses = [rows[i] for i in train]
    table(OUT/f'auto{j}.csv',statuses)
    costs = dict(autonomous=sum(r['end'] for r in statuses),query=steps,critical=psteps)
    stats = dict(step=ck['step'],source=source,safe=sum(r['y']==0 for r in statuses),
        new=len(new),total_new=len(history)+len(new),old_lost=sum(not base[i] and rows[i]['y']!=0 for i in train),
        new_lost=sum(rows[i]['y']!=0 for i in history),recovered=sum(r['recovered'] for r in statuses),
        base_recovered=sum(r['base_recovered'] for r in statuses),
        selected=len(demos),critical=len(priority),demo_failed=sum(rows[i]['y']!=0 for i in demo_maps),
        never_demo=sum(base[i]!=0 and i not in demo_maps for i in train),
        costs=costs,seconds=round(monotonic()-start,1))
    dump(OUT/f'auto{j}.json',stats)
    save(data,dict(parent_id=parent_id,source=source,step=ck['step'],demo=pack_segments(demos),
                   critical=pack_segments(priority),new=pack_segments(new),lost=lost,info=stats))
    print(stats)


def smoke():
    """Randomly initialized networks only. No artifacts from this check enter collection."""
    global device
    device = 'cpu'
    ids = train[:16]+[i for i in train[16:] if 3<float(roster[i]['initial_distance'])<15][:24]
    env = environment([roster[i] for i in ids],TROOT)
    try:
        agent,_,_ = model11.cv12_model.create_agent(env.envs[0],'D',seed=1,compile_flag=False)
        agent.model.eval()
        install(agent.model.state_dict(),env.envs[0])
        x = env.actor_observations()[:,0]
        with torch.inference_mode():
            z = agent.model.encode(torch.as_tensor(x,device=agent.device),None)
            action = agent.model._pi(z)[:,:2].tanh()
            torch.testing.assert_close(encode(x),z.cpu(),atol=1.e-5,rtol=1.e-5)
            torch.testing.assert_close(pi(encode(x),m),action.cpu(),atol=1.e-5,rtol=1.e-5)
    finally:
        env.close()
    u = drive(ids,m,record=True)
    y,e = drive(ids,m,forced=(u['a'],np.zeros(len(ids)),u['end']))
    np.testing.assert_array_equal(y,u['y'])
    np.testing.assert_array_equal(e,u['end'])
    # The native transition after arrival can have speed zero. Test velocity only
    # where the pre-action state at the next tick exists.
    live = np.arange(90)<e[:,None]
    np.testing.assert_allclose(u['motion'][:,:90,2][live],u['x'][:,:,2][live]*100,atol=1.e-5)
    x0 = u['motion'][:,:90][live]
    x1 = u['motion'][:,1:][live]
    acc,turn = u['a'][live].T
    v = np.clip(x0[:,2]+.4*acc,-100,100)
    beta = np.tanh(.5*np.tan(turn))
    angle = x0[:,3]+beta
    yaw = x0[:,3]+.1*v*np.cos(beta)*np.tan(turn)/(30*u['x'][:,:,4][live])
    pred = np.array([x0[:,0]+.1*v*np.cos(angle),x0[:,1]+.1*v*np.sin(angle),yaw]).T
    err = abs(pred-x1[:,[0,1,3]]).max(0)
    print('random model parity and replay',len(ids),live.sum(),'native x y yaw max errors',err)
    assert err.max()<1.e-4
    jobs = [(i,0,u['a'][k]) for k,i in enumerate(ids) if k>=16 and y[k] and e[k]>5]
    demos,acts,_ = branch08(jobs[:2])
    print('08 tiny sample',len(demos),len(acts))
    from traj17 import windows,native_check
    from io import BytesIO
    auto = [segment(u,k,i,0,e[k]) for k,i in enumerate(ids) if y[k]==0]
    buf = BytesIO()
    torch.save(pack_segments(auto+demos),buf)
    buf.seek(0)
    d = torch.load(buf,weights_only=True,map_location='cpu')
    print('sample',len(auto),len(demos),d['z'].shape,native_check(d,windows(d)))
    # Check the GPU branch path too. The simulated sample remains in memory.
    device = 'cuda'
    env = environment([roster[ids[0]]],TROOT)
    try:
        install(agent.model.state_dict(),env.envs[0])
        with torch.inference_mode():
            torch.testing.assert_close(pi(encode(x),m),action,atol=1.e-5,rtol=1.e-5)
    finally:
        env.close()
    print('GPU branch control parity passed')


if __name__=='__main__':
    mode = sys.argv[1]
    enforce_strict_fp32(1 if mode=='smoke' else EVAL_SEED,label='Pilot17/collect')
    if mode=='smoke':
        smoke()
    else:
        OUT.mkdir(exist_ok=True)
        load_policy(where='cuda' if mode=='shard' else 'cpu')
        parent_id = digest(EMA)
        if mode=='shard':shard(int(sys.argv[2]),int(sys.argv[3]),parent_id)
        elif mode=='pack':pack(parent_id)
        elif mode=='round':collect(int(sys.argv[2]),parent_id)
        elif mode=='final':collect(9,parent_id)
        else:raise ValueError(mode)
