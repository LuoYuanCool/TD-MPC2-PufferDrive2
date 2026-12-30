"""Separate CPU-only SDC simulation process using Pilot05's already built bridge.
No native training bindings or CUDA. The policy is the frozen encoder and a deterministic head.
"""
from core09 import *
import time, argparse
import types
root=P05
sys.path[:0]=[str(root/x) for x in ('.','../pilot_02_mppi','../pilot_01','..','../..','../pilot_03_actor','../pilot_04_collection')]

import common_sp
common_sp.ensure_cache_env=lambda:{}
import build05
build05.compile_native=lambda:None
stub=types.ModuleType("offline_common")
stub.read=lambda p: json.loads(Path(p).read_text())
sys.modules["offline_common"]=stub
sys.modules['first_life']=types.SimpleNamespace(FirstLifeCollector=object)
sys.modules['trainer.pufferdrive']=types.SimpleNamespace(write_jsonl=None)
import env05
import inspect
src=inspect.getsource(env05._private_bridge)
src="def readonly_bridge():\n    dest=BUILD/'ddr_bridge_all.so'\n"+src[src.index('    lib = ct.CDLL'):]
gl=dict(vars(env05.cv6_env))
exec(src,gl)
env05._private_bridge=gl['readonly_bridge']

import mixed_env as me
def select(dic,pref):return {k[len(pref):]:v for k,v in dic.items() if k.startswith(pref)}
def sim(x):return x.reshape(-1,64,8).softmax(-1).reshape(-1,512)
def encnet(driver,w):
 net=me.continuous_ppo.TanhDrive(driver,**me.NATIVE_CONFIG['policy'])
 del net.actor,net.value_fn,net.log_std
 wd=select(w,'_encoder.state.physical.')
 net.load_state_dict({k:v for k,v in wd.items() if not k.startswith('projection.')},strict=True)
 return net.eval().requires_grad_(False)
def encode(x,net,w):
 v=net.encode_observations(x[:,:1121])
 name='_encoder.state.physical.projection'
 phys=sim(ln(lin(v,w,name),w,name))
 ctx=torch.cat(((x[:,1121:1124]-1.)/w['_encoder.state.half_range'],x[:,-1:]),1)
 q='_encoder.state.behavior.'
 b=lin(F.mish(lin(ctx,w,q+'0')),w,q+'2')
 return torch.cat([phys,b,x[:,-2:-1]],1)

def manifest(c):
    with open(MAN/f'{c}.csv') as f:
        return {int(r['map_id']):r for r in csv.DictReader(f) if r['is_sdc']=='True' and r['starts_inside_goal_radius']=='False'}
train=manifest('train')
TROOT=load(MAN/'train.json')['map_dir']
VROOT=load(MAN/'fixed.json')['map_dir']
cohorts=['fixed','independent','fresh']
test={i:dict(r,cohort=c) for c in cohorts for i,r in manifest(c).items()}
assert len(test)==736
assert not ({r['scenario_id'] for r in train.values()} & {r['scenario_id'] for r in test.values()})
with np.load(TRAIN) as q:trainids=set(q['maps'].tolist())
with np.load(DEV) as q:devids=list(map(int,q['maps']))
assert len(trainids)==7953 and len(set(devids))==768
assert trainids.isdisjoint(devids) and trainids.union(devids)==set(train)
assert {train[i]['scenario_id'] for i in trainids}.isdisjoint(train[i]['scenario_id'] for i in devids)
def new(ids,split):
    ids=list(map(int,ids))
    if split=='train':assert set(ids)<=trainids
    elif split=='dev':assert set(ids)<=set(devids)
    else:assert split=='test' and set(ids)<=set(test)
    index=test if split=='test' else train
    env=env05.VehicleEnv(VROOT if split=='test' else TROOT,len(ids),20261119,1,map_ids=ids,
                          evaluation=True,condition_mode='default',route='Global')
    for i,key in enumerate(ids):
        r=index[key];w=env.slot_identity(i,0)
        assert (w['scenario_id'],int(w['track_id']))==(r['scenario_id'],int(r['track_id']))
    return env
m=parent()
def encoder():
    e=new([min(trainids)],'train')
    try:return encnet(e.envs[0],m)
    finally:e.close()
net=encoder()
@torch.no_grad()
def emb(a):return torch.cat([encode(x,net,m) for x in torch.from_numpy(a).split(256)])
@torch.no_grad()
def drive(ids,w,split='train',forced=None,record=False,teacher_at=None):
    n=len(ids);env=new(ids,split)
    live=np.ones(n,bool);y=np.full(n,-1,np.int32);end=np.zeros(n,np.int32)
    if record:
        xs=np.zeros((n,90,1126),np.float32);acts=np.zeros((n,90,2),np.float32)
    try:
        for t in range(90):
            if not live.any():break
            obs=env.actor_observations()[:,0]
            free=live.copy()
            a=np.zeros((n,env.cap,2),np.float32)
            if forced is not None:
                tape,begin,stop=forced
                on=live&(begin<=t)&(stop>t)
                free[on]=False
                a[on,0]=tape[on,t]
            if teacher_at is not None:
                one=free&(t==teacher_at)
                if one.any():a[one,0]=pi(encode(torch.from_numpy(obs[one]),net,m),m).numpy()
                free[one]=False
            if free.any():a[free,0]=pi(encode(torch.from_numpy(obs[free]),net,m),w).numpy()
            if record:
                xs[live,t]=obs[live];acts[live,t]=a[live,0]
            out=env.step_all_agents(a,live)
            hit=out['events'][:,0]
            done=live&((hit>0)|out['terminated'][:,0].astype(bool)|out['truncated'][:,0].astype(bool))
            y[done]=np.where(hit[done]>0,hit[done],np.where(out['reached'][done,0],0,3))
            end[done]=t+1
            live&=~done
        assert (y>=0).all()
        return (y,end,xs,acts) if record else (y,end)
    finally:env.close()
def prepare():
    print('checking map identities and data integrity')
    data_id=load(P08/'data/identity.json')
    assert data_id=={'train':digest(TRAIN),'dev':digest(DEV)}
    root_id=digest(PARENT)
    with np.load(TRAIN) as f:
        dx=f['demo_x'];da=f['demo_a'];rx=f['ref_x'];ra=f['ref_a']
        assert len(dx)==3993 and len(rx)==53752 and set(f['demo_mid'])<=trainids
        z=emb(dx);print('encoded demos',list(z.shape))
        r=emb(rx)
        error=(torch.cat([pi(b,m) for b in r.split(512)])-torch.from_numpy(ra)).abs()
        print('max and mean abs ref error',float(error.max()),float(error.mean()))
        assert float(error.mean())<1e-4 and float(error.max())<.01
        save(ROOT/'data/cache.pt',dict(demo=z,act=torch.from_numpy(da),mid=torch.from_numpy(f['demo_mid'].astype('int64')),
             ref=r,ref_act=torch.from_numpy(ra),parent_id=root_id,train_id=data_id['train']))
        dump(ROOT/'data/identity.json',dict(parent=root_id,data=data_id,cache=digest(ROOT/'data/cache.pt'),nref=len(rx),
             ndemo=len(dx),training_maps=len(trainids),internal_dev=len(devids),outside=len(test),error=float(error.max())))
    print('cache ready')
def evaluate(group,split,cp=None):
    now=time.monotonic()
    assert group=='A' or cp is not None
    w=m
    if cp is not None:
        ck=get(cp);assert ck['parent_id']==digest(PARENT)
        w=ck['head']
    ids=list(test) if split=='test' else devids
    idx=test if split=='test' else train
    rows=[]
    for j in range(0,len(ids),48):
        batch=ids[j:j+48]
        y,end=drive(batch,w,split)
        for i,u,k in zip(batch,y,end):
            r=idx[i]
            rows.append(dict(map_id=i,scenario_id=r['scenario_id'],track_id=r['track_id'],outcome=int(u),
                          steps=int(k),cohort=r.get('cohort','dev')))
    counts=classifier([r['outcome'] for r in rows])
    if group=='A':
        if split=='test':
            assert counts==[620,63,20,33],counts
            ref={int(r['map_id']):r for r in csv.DictReader(open(P05/'tables/vehicles.csv')) if r['mode']=='ego' and r['label']=='ema350' and r['starts_inside_goal_radius']=='False'}
            assert len(ref)==len(rows) and all(('safe','incident','incident','dnf')[r['outcome']]==ref[r['map_id']]['outcome'] for r in rows)
        else:
            with np.load(DEV) as f:np.testing.assert_array_equal([r['outcome'] for r in rows],f['baseline'])
    table(ROOT/group/f'{split}.csv',rows)
    summary=dict(group=group,split=split,counts=counts,elapsed=round(time.monotonic()-now,3),checkpoint=digest(cp or PARENT))
    dump(ROOT/group/f'{split}.json',summary)
    print(summary)
if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare()
    else:evaluate(sys.argv[1],sys.argv[2],Path(sys.argv[3]) if len(sys.argv)>3 else None)
