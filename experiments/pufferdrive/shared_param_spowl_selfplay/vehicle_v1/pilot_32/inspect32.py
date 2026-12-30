from pilot_model import *
import inspect,json,torch
from train import route_spec
from train02 import frozen_training_pool
from unittest.mock import patch
from vehicle_v1.env import cv6_env
cv4.base.enforce_strict_fp32(1,label='P32-interfaces')
s=route_spec('D')
cfg,_=cv4.load_spowl_cfg_and_safety(lr=s['learning_rate'],compile_flag=True,seed=1)
with patch.object(cv6_env.cv4,'training_pool',lambda d,v,n:frozen_training_pool(cfg.drive_map_dir,v,n)):
 e=VehicleEnv(str(Path(__file__).resolve().parent/'maps'),1,1,1,evaluation=False,route='Global')
try:
 ag,_,_=create_agent(e.envs[0],'D',seed=1)
 enc=ag.model._encoder['state']
 print(inspect.getsource(enc.physical.encode_observations))
 print([(g['lr'],len(g['params'])) for g in ag.optim.param_groups])
 print(e.track_ids[0,:6]);print(e.dump()[:2])
finally:e.close()
