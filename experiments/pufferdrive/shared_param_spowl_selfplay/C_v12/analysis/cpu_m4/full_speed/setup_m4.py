"""M4 private observer, using the C_v12 native bridge and cpu_m123's read-only recorder."""
import ctypes as ct
import json, os, sys, sysconfig, subprocess
from pathlib import Path
OUT=Path(__file__).resolve().parent
ORIG=OUT.parent.parent/'cpu_m123'
sys.path.insert(0,str(ORIG))
from base import ROOT, EXP, torch, np, pd, inputs, network
import collect, m1
from collect import cv, EVAL_SEED
from cv6_env import PUFFER
from C_v9.evaluate import MANIFESTS
D=OUT/'native'
cv.BUILD=D
COHORTS=tuple(inputs.COUNTS)
CANDIDATES=('B1','D1','B2','D2','B3','D3')
KEY=['scenario_id','track_id']
def groups():
    return [g for g in CANDIDATES if (ROOT/g/'logs/complete.json').is_file() and
            (ROOT/g/'checkpoints/step-00300000.pt').is_file() and
            all(inputs.ready(g,300000,c) for c in COHORTS)]

def build():
    D.mkdir(exist_ok=True)
    # No M1 DDR counterfactual or historical build lock. Only pre/post entities and contacts.
    src=ROOT/'build/native'
    drive=(src/'drive_observed_all.h').read_text()
    for anchor,line in [('int collision_check(Drive *env, int agent_idx) {',(ORIG/'monitor.h').read_text()),
                        ('            car_collided_with_index = index;', '            all_contacts(env,agent_idx,index);'),
                        ('    cv6_capture_motion(env);','    record_entities(env,18);')]:
        assert drive.count(anchor)==1
        drive=drive.replace(anchor,line+'\n'+anchor)
    drive=drive.replace('    record_all_agents(env);','    record_all_agents(env);\n    mon=NULL;')
    (D/'drive_observed_all.h').write_text(drive)
    bridge=(src/'ddr_bridge_all.c').read_text().replace('        c_step(env);','        mon=buffers+i*32;\n        c_step(env);')
    bridge+="""
API void snapshot(Drive **envs, int n, const unsigned char *live, float *out) {
    for (int i=0; i<n; ++i) if(live[i]) {
        mon=(Lane)out+i*32;
        record_entities(envs[i],0);
        mon=NULL;
    }
}
"""
    (D/'ddr_bridge_all.c').write_text(bridge)
    ray=PUFFER/'raylib-5.5_linux_amd64'
    cmd='gcc -O2 -flto=1 -fPIC -fwrapv -DNDEBUG -shared -fopenmp -fvisibility=hidden -ffunction-sections -fdata-sections -Wl,--gc-sections -Wl,-Bsymbolic-functions -Wno-unused-result -Wno-implicit-function-declaration'.split()
    for inc in [D,src,PUFFER/'pufferlib/ocean/drive',ray/'include',sysconfig.get_path('include')]:
        cmd+=['-I',str(inc)]
    subprocess.run(cmd+[str(D/'ddr_bridge_all.c'),str(ray/'lib/libraylib.a'),'-lm','-o',str(D/'observer.part')],check=True)
    (D/'observer.part').replace(D/'observer.so')

def setup():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.getpriority(os.PRIO_PROCESS,0)>=15
    assert torch.get_num_threads()==2 and torch.get_num_interop_threads()==1 and not torch.cuda.is_initialized()
    if not (D/'observer.so').exists() or (OUT/'setup_m4.py').stat().st_mtime>(D/'observer.so').stat().st_mtime:
        build()
    lib=collect.bridge(False)
    lib.snapshot.argtypes=[ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p]
    lib.bind_records.argtypes=[ct.c_void_p,ct.c_int]
    lib.snapshot.restype=lib.bind_records.restype=None
    print('CPU nice',os.getpriority(os.PRIO_PROCESS,0),'threads',torch.get_num_threads(),'GPU hidden','groups',groups())
    return lib

def load(g):
    data=torch.load(ROOT/g/'checkpoints/step-00300000.pt',weights_only=False,map_location='cpu',mmap=True)
    assert (data['experiment'],data['group'],data['gradient_updates'],data['spec']['seed'])==('C_v12',g,300000,int(g[1]))
    assert data['spec']['gamma_goal']==.99
    ag,read=network.build(data)
    assert read is not None and ag.cfg.drive_envs==16
    return ag,read

def scene_list(g,c):
    manifest=json.loads(MANIFESTS[c].read_text()) if c!='fixed' else None
    maps=manifest['map_ids'] if manifest else collect.fixed
    arch=json.loads((inputs.folder(g,300000,c)/'default_actor.json').read_text())
    assert (arch['map_ids'],arch['evaluation_seed'],arch['route'],arch['condition_mode'])==(maps,EVAL_SEED,'Global','default')
    assert len(set(maps))==len(maps)==256
    return maps

def make_env(ag,maps):
    env=cv.CV6Env(ag.cfg.drive_validation_dir,len(maps),EVAL_SEED,2,map_ids=maps,evaluation=True,condition_mode='default',route='Global')
    assert env.cap==32 and env.cfg['dt']==.1
    return env

if __name__=='__main__':
    lib=setup()
    ag,read=load('B1')
    env=make_env(ag,scene_list('B1','fixed')[:16])
    r=np.zeros((env.size,32,192),'f')
    lanes=np.ones(env.size,'u1')
    lib.snapshot(env.ptrs,env.size,lanes.ctypes.data,r.ctypes.data)
    print((r[...,0]==3).sum(),env.active_mask.sum(),env.slot_identity(0,0))
    env.close()
