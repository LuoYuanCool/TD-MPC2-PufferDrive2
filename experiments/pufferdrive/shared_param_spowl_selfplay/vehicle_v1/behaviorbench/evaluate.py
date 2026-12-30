"""Run frozen Pilot29 in the unmodified BehaviorBench evaluator, keeping full-precision Eq. 1 scores."""
import os, csv, json, math, time, argparse, hashlib, random, logging, sys, functools
from pathlib import Path
from dataclasses import asdict
import numpy as np
import torch
from pufferlib.planning.registry import load_eval_config, create_traffic_controller, create_ego_planner
from pufferlib.evaluation import Evaluator,EvaluatorConfig
from pilot29_planner import Pilot29Planner
B=Path(os.environ['B']); A=Path(os.environ['A']); U=Path(os.environ['U'])
TRAFFIC=('idm','ppo','smart','expert','conditioned_aggr','conditioned_normal','conditioned_caut','conditioned_mix')
NAMES={'pufferinter':'interactive1k','pufferrandom':'random1k'}
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def eq1(m):
    behavior=(m.score_comfort,m.score_l_align,m.score_l_center)
    events=(m.collision_rate,m.offroad_rate,m.at_fault_collision_rate)
    if not all(math.isfinite(v) and 0<=v<=1 for v in behavior+events):
        raise ValueError('invalid per-agent logs '+str(m))
    success=bool(m.goal_reached) and not (m.offroad_rate>0 or m.at_fault_collision_rate>0)
    return 100*int(success)*(.2*behavior[0]+.5*behavior[1]+.3*behavior[2])
def setting(traffic,split,out,ego):
    cfg=load_eval_config([])
    cfg['eval']['split']=split
    cfg['traffic']['type']=traffic
    cfg['planner']['type']=ego
    for k,v in [('traffic',traffic),('planner',ego)]:
        if v in ('idm','expert','pilot29'):continue
        w='conditioned_ppo.pt' if v.startswith('conditioned') else ('SMART_epoch_030.pt' if v=='smart' else 'simple_ppo.pt')
        assert (U/'weights'/w).is_file()
        cfg[k][v].update(weights_path=str(U/'weights'/w),device='cpu')
    ev=cfg['eval']
    profiles=cfg['traffic'].get(traffic,{}).get('creward_profiles',[])
    cond=traffic.startswith('conditioned')
    if cond:assert len(profiles)==(3 if traffic=='conditioned_mix' else 1)
    ec=EvaluatorConfig(split=split,output_dir=str(out),goal_behavior=int(ev['goal_behavior']),
        episode_length=int(ev['episode_length']),termination_mode=int(ev['termination_mode']),
        collision_behavior=int(ev['collision_behavior']),offroad_behavior=int(ev['offroad_behavior']),
        action_type=ev['action_type'],dynamics_model=ev['dynamics_model'],reward_conditioning=cond,
        creward_deterministic=cond,creward_traffic=list(profiles))
    return cfg,ec
def one(traffic,root,split,out,ids,ego='pilot29'):
    random.seed(42);np.random.seed(42);torch.manual_seed(42)
    os.environ['DRIVE_BINARIES_DATA_ROOT']=os.path.join('..','storage',root.name)
    assert len(os.fsencode(os.path.join(os.environ['DRIVE_BINARIES_DATA_ROOT'],split,'map_000000.bin')))<100
    manifest=root/split/'manifest.csv'
    rows=list(csv.DictReader(manifest.open()))
    assert all(r['new_filename']==f'map_{i:06d}.bin' for i,r in enumerate(rows))
    if root.name=='official':
        proof=json.loads((manifest.parent/'provenance.json').read_text())
        assert len(proof)==len(rows)==1000
        for i,rec in enumerate(proof):
            assert all(rec[k]==v for k,v in rows[i].items()) and rec['scenario_id']
        rows=proof
    cfg,ec=setting(traffic,split,out,ego)
    out.mkdir(exist_ok=True,parents=True)
    pilot=Pilot29Planner if ego=='pilot29' else functools.partial(create_ego_planner,cfg)
    factory=functools.partial(create_traffic_controller,cfg)
    fast=os.environ.get('BB_FAST')=='1'
    if fast:
        import views
        if traffic not in ('idm','expert'):
            factory=views.shared(factory)
        if ego=='ppo':
            cached=views.shared(lambda env,ac,i: create_ego_planner(cfg,env,ac,None,i))
            pilot=lambda env,ac,other,i:cached(env,ac,i)
    def checked(env,ac,other,idx):
        state=env.get_state()
        if isinstance(state,list):state=state[0]
        ent=state['active_agent_indices'][idx]
        if int(ent)!=int(rows[expected]['ego_agent_idx']) or env.map_ids[0]!=expected:
            raise ValueError('manifest ego/map mismatch')
        if fast:views.install(env,state)
        return pilot(env,ac,other,idx)
    ev=Evaluator(ec,checked,factory)
    egos=ev._load_manifest()
    assert len(egos)==len(rows)
    stream=out/(traffic+'.jsonl')
    cfg['manifest_sha256']=sha(manifest)
    cfg['model_sha256']=sha(B/'pilot29_130k.ts') if ego=='pilot29' else sha(U/'weights/simple_ppo.pt')
    cfg['source']=root.name
    if fast:cfg['cached_view']=True
    cfg['seed']=42
    cfgtext=json.dumps(cfg,indent=2,sort_keys=True)
    cf=stream.with_suffix('.config.json')
    if cf.exists() and cf.read_text()!=cfgtext:raise ValueError('configuration changed')
    if not cf.exists():cf.write_text(cfgtext)
    seen=set()
    if stream.exists():
        for line in stream.read_text().splitlines():
            k=json.loads(line)['map_id']
            if k in seen: raise ValueError('duplicate')
            seen.add(k)
    start=time.monotonic()
    with stream.open('a',buffering=1) as fp:
        for expected in ids:
            if expected in seen:continue
            result=ev._evaluate_map(expected,expected,ego_agent_idx=egos[expected])
            if not result or result[0] is None:raise RuntimeError(f'{root}/{split}/{expected}/{traffic} failed, refusing to skip')
            m,snaps=result
            assert m.map_id==expected and 1<=m.num_steps<=90
            data=asdict(m)
            if not math.isfinite(data['final_goal_distance']):data['final_goal_distance']=None
            data.update(ego_entity=egos[expected],traffic=traffic,planner=ego,eq1_x100=eq1(m),scenario=rows[expected].get('scenario_id',''),snapshots=snaps)
            if root.name=='official':
                data['source_map_id']=int(rows[expected]['map_id'])
                data['track_id']=int(rows[expected]['track_id'])
            fp.write(json.dumps(data,allow_nan=False,default=lambda v:v.item() if isinstance(v,np.generic) else list(v))+'\n')
            seen.add(expected)
            if len(seen)%100==0:print(root.name,split,traffic,len(seen),round(time.monotonic()-start,1),flush=True)
    print('done',root.name,split,traffic,len(seen),round(time.monotonic()-start,2),flush=True)
if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    logging.basicConfig(level=logging.WARNING)
    ap=argparse.ArgumentParser()
    ap.add_argument('suite',choices=['smoke','official','supplement','overlap'])
    ap.add_argument('split',choices=NAMES)
    ap.add_argument('traffic',choices=(*TRAFFIC,'all'))
    ap.add_argument('--ego',choices=('pilot29','ppo'),default='pilot29')
    ap.add_argument('--start',type=int,default=0); ap.add_argument('--stop',type=int)
    args=ap.parse_args()
    root=A/args.suite
    p=root/args.split/'manifest.csv'
    manifest=list(csv.DictReader(p.open()))
    if args.suite=='official':
        reference=U/'pufferlib/resources/splits'/(NAMES[args.split]+'.csv')
        assert len(manifest)==1000 and sha(p)==sha(reference)
        assert (root/'verified.json').exists()
    stop=args.stop or len(manifest)
    assert 0<=args.start<stop<=len(manifest)
    for tt in TRAFFIC if args.traffic=='all' else [args.traffic]:
        out=A/'results'/args.suite/args.ego/args.split
        if args.suite=='smoke' and os.environ.get('BB_FAST')=='1':out=out/'cached'
        if args.start!=0 or stop!=len(manifest):out=out/f'part_{args.start}_{stop}'
        one(tt,root,args.split,out,range(args.start,stop),args.ego)
