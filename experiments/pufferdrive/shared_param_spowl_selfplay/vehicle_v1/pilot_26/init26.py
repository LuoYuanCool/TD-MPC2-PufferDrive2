from base26 import *
from world26 import Dual
from pilot_model import cv4,VehicleEnv,create_agent,Collector,Replay,fit
from train import route_spec,warm_start
from train02 import frozen_training_pool
from readout import OnlineReadout
from unittest.mock import patch
from vehicle_v1.env import cv6_env
from copy import deepcopy
import inspect,dataclasses,platform
base=cv4.base
def spec_for(k):
 spec=route_spec('D' if k>=100000 else 'common')
 spec.update(imagine_h=1,initialization='scratch',run=RUN,arm=ARM,actor_encoder_lr=1e-5)
 return spec
def setup(k=0):
 spec=spec_for(k)
 cfg0,_=cv4.load_spowl_cfg_and_safety(lr=spec['learning_rate'],compile_flag=True,seed=1)
 def admission(directory,validation_dir,n):
    assert Path(directory)==HOME/'maps'
    return frozen_training_pool(cfg0.drive_map_dir,validation_dir,n)
 with patch.object(cv6_env.cv4,'training_pool',admission):
    env=VehicleEnv(str(HOME/'maps'),cfg0.drive_envs,1,cfg0.drive_workers,evaluation=False,route='Global')
 ag,cfg,safety=create_agent(env.envs[0],spec['method'],seed=1)
 ag.ec=deepcopy(ag.model._encoder)
 w=ag.model._encoder.state_dict();c=ag.ec.state_dict()
 assert all(torch.equal(w[n],c[n]) and w[n].data_ptr()!=c[n].data_ptr() for n in w)
 assert not ag.optim.state and not ag.pi_optim.state and abs(ag.optim.param_groups[0]['lr']-.00009)<1e-12
 assert env.pool_info['candidate_maps']==10000 and env.size==16 and cfg.batch_size==256 and cfg.horizon==3
 assert cfg.entropy_coef==spec['entropy_coef'] and (float(ag.discount),float(ag.cost_discount))==(.95,.997)
 rep=Replay(cfg,spec['recent_replay_rows'],env.max_steps,spec['mode'])
 return spec,env,ag,rep
def groups(ag):
 names={id(p):n for n,p in ag.model.named_parameters()}
 names.update({id(p):'ec.'+n for n,p in ag.ec.named_parameters()})
 return {n:[dict(lr=g['lr'],names=[names[id(p)] for p in g['params']]) for g in opt.param_groups] for n,opt in [('wm',ag.optim),('actor',ag.pi_optim)]}
def state(ag,l):
 return dict(model=ag.model.state_dict(),ec=ag.ec.state_dict(),scale=ag.scale.state_dict(),learner=l.state_dict(),
    readout=l.online.state_dict(),optimizer=ag.optim.state_dict(),policy_optimizer=ag.pi_optim.state_dict(),groups=groups(ag),joint=l.joint_count)
def scratch():
 f=lock('train');dest=root/'restore/seed0.pt'
 assert not dest.exists() and not (root/'restore/latest.json').exists()
 assert rd(root/'proof/maplock.json')['contract']==sha(HOME/'contract.json')
 precision=base.enforce_strict_fp32(1,label=RUN)
 spec,env,ag,rep=setup();col=Collector(env)
 try:
    a=deploy(ag);h=digest(a);w=digest(ag.model._encoder.state_dict())
    init=dict(sha=h,ew=w,ec=digest(ag.ec.state_dict()),versions=modules(),spec=spec,layout=base.layout_of(env.envs[0]),
       torch=torch.__version__,cuda=torch.version.cuda,device=torch.cuda.get_device_name(),python=platform.python_version(),
       cfg=dataclasses.asdict(ag.cfg),precision=precision,contract=sha(HOME/'contract.json'))
    assert init['ew']==init['ec']
    write(root/'proof/initial.json',json.loads(json.dumps(init,default=str)))
    print('isolated initial',h,'ew',w,'runtime',init['torch'],flush=True)
    # Validate optimizer layout before any environment warm-up.
    l=Dual(ag,spec,None)
    print('groups',[(len(g['params']),g['lr']) for g in ag.pi_optim.param_groups])
    with (root/'logs/episodes.jsonl').open('x') as log:
        pulse(0,'warmup')
        warm,l.online=warm_start(env,ag,col,rep,spec,log)
        log.flush();offset=log.tell()
    print('WARM',warm,flush=True)
    assert h==digest(deploy(ag)) and digest(ag.model._encoder.state_dict())==w
    obj=dict(run=RUN,arm=ARM,contract=init['contract'],gradient_updates=0,warm=warm,layout=init['layout'],spec=spec,**state(ag,l),
     simulator=env.save(),collector=col.save(),replay=rep.save_state(),rng=base.rng_state(),offsets={'episodes':offset},vstep=625)
    save(dest,obj)
    assert snapshot(ag,0)==h
    write(root/'proof/zero.json',dict(run=RUN,k=0,hash=sha(dest),bytes=dest.stat().st_size,policy=h,readout=warm,groups=groups(ag),
      ew_unchanged=True,control_unchanged=True,rows=rep.total_rows,episodes=rep.num_eps))
    pulse(0,'preheated',checkpoint=str(dest));print('SEED0_SAVED',dest)
 finally:env.close()
if __name__=='__main__':scratch()
