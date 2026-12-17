"""Historical on-disk paths only, fresh interpreter. Never call a historical builder."""
import ctypes as ct, sys, os, json
from pathlib import Path
import common_sp as common
common.CACHE_DIR=Path(os.environ['TMPDIR'])
common.add_readonly_sys_paths()
from paths import PUFFER,PPO
from mixed_env import NATIVE_CONFIG, CAP, selected_map, drive
import snapshots
import numpy as np
expected=common.ROOT/'C_v12/build/native/ddr_bridge_all.so'
lib=ct.CDLL(str(expected))
assert Path(drive.binding.__file__).parent==PUFFER/'pufferlib/ocean/drive'
assert Path(snapshots.lib._name)==PPO/'build/native_state.so'
os.chdir(PUFFER)
cfg=NATIVE_CONFIG['env']
assert cfg['control_mode']=='control_agents'
argv=dict(cfg,map_dir=sys.argv[1],num_maps=6,control_mode='control_vehicles')
# Old vehicle-mode order defect, using original functions to check isolation.
rows=[]
for m in (0,1):
    n=lib.controllable_count(os.fsencode(Path(sys.argv[1])/f'map_{m:03d}.bin'),32,0,0,0)
    with selected_map(m,n):
        env=drive.Drive(**dict(argv,num_agents=n),seed=1)
    env.reset(seed=1)
    env.actions[:]=0
    drive.binding.vec_step(env.c_envs)
    obs=env.observations[0,15:22]
    rows.append([round(float(obs[0]*50),4),round(float(obs[6]*100),4)])
    env.close()
assert rows==[[8.5,0.],[8.,0.]],rows
print(json.dumps(dict(binding=drive.binding.__file__,bridge=lib._name,snapshot=snapshots.lib._name,
                      mode=cfg['control_mode'],old_order_xy_speed=rows)))
