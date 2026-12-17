"""Generate one private native source tree, starting from the installed sources."""
import fcntl
import os
import sys
import sysconfig
from pathlib import Path
import subprocess
import numpy as np

ROOT = Path(__file__).resolve().parent
SP = ROOT.parent
BUILD = ROOT/'build/native'
sys.path.insert(0, str(SP))
import common_sp as common
common.CACHE_DIR = ROOT/'build/cache'
common.ensure_cache_env()
common.add_readonly_sys_paths()
from paths import PUFFER, PPO
SRC = PUFFER/'pufferlib/ocean/drive'
RAY = PUFFER/'raylib-5.5_linux_amd64'


def put(name, s):
    p = BUILD/name
    if not p.exists() or p.read_text() != s:
        tmp=p.with_suffix(p.suffix+'.part')
        tmp.write_text(s)
        tmp.replace(p)
    return p


def change(s,a,b):
    if s.count(a)!=1: raise ValueError(f"Expected single installed source anchor {a!r}")
    return s.replace(a,b)


def generate():
    src=(SRC/'drive.h').read_text()
    drive=subprocess.run(['patch','--quiet','--batch','--forward','--fuzz=0','-o','-',str(SRC/'drive.h')],
                         input=(ROOT/'reference/drive_vehicle_v2.patch').read_bytes(),cwd=BUILD,
                         stdout=subprocess.PIPE,check=True).stdout.decode()
    i=drive.index('// Only used in the isolated')
    assert src[:src.index('void set_start_position(')]==drive[:i]
    drive=drive[:i]+(ROOT/'velocity.h').read_text()+'\n'+drive[drive.index('void set_start_position('):]
    drive=change(drive,'set_replay_velocity(e, env->init_steps);','set_replay_velocity(e, env->init_steps, env->dt);')
    drive=change(drive,'set_replay_velocity(agent, t);','set_replay_velocity(agent, t, env->dt);')
    i=drive.index('            // For CONTROL_VEHICLES')
    j=drive.index('    // Set up initial active agents',i)
    drive=drive[:i]+"""        }
    }
    // A second pass over admitted non-controlled objects. Membership is
    // independent of when the last controllable slot was filled.
    for (int j=0; j<env->static_agent_count; ++j) {
        int i=static_agent_indices[j];
        Entity *e=env->entities+i;
        if ((e->type==VEHICLE || e->type==PEDESTRIAN || e->type==CYCLIST)
                && e->traj_valid && e->array_size>env->init_steps && e->traj_valid[env->init_steps]) {
            expert_static_agent_indices[env->expert_static_agent_count++]=i;
            e->mark_as_expert=1;
        }
    }

"""+drive[j:]
    put('drive.h',drive)
    put('binding.c',(SRC/'binding.c').read_text())
    put('drive.py',(SRC/'drive.py').read_text().replace( 'ini_file="pufferlib/config/ocean/drive.ini"',
                          f'ini_file="{PUFFER}/pufferlib/config/ocean/drive.ini"'))
    put('native_state.c',(PPO/'native_state.c').read_text())
    put('snapshots.py',change((PPO/'snapshots.py').read_text(),'str(ROOT / "build/native_state.so")',repr(str(BUILD/'native_state.so'))))
    # Never call the original bridge builder from the private environment.
    s=(SP/'bridge/all_agents_env.py').read_text()
    s=s[:s.index('@lru_cache')]+'''def bridge_all():
    from vehicle_v1.env import bridge
    return bridge()


'''+s[s.rindex('@lru_cache'):]
    s=change(s,'CAP, 1, 0, NATIVE_CONFIG', 'CAP, 0, 0, NATIVE_CONFIG')
    s=change(s,'map_dir=self.map_dir)', 'map_dir=self.map_dir,control_mode="control_vehicles",init_mode="create_all_valid")')
    s=change(s,'!= "control_agents"','!= "control_vehicles"')
    s=change(s,'env.control_mode != 1','env.control_mode != 0')
    put('all_agents_env.py',s)
    s=(SP/'C_v6/cv6_env.py').read_text()
    s=change(s,'ROOT = Path(__file__).resolve().parent',f'ROOT = Path({str(ROOT)!r})')
    s=change(s,'drive = (src / "drive.h")','drive = (BUILD / "drive.h")')
    s=change(s,'    return c + """','''    c = sub(c, "                if (env->timestep == env->init_steps && e->respawn_timestep == -1)\\n                    life->history.unsafe = e->collision_state != 0;", "                life->history.unsafe = 0; /* reset has no action */")
    return c + """''')
    s=change(s,'#include "cv6_probe.h"','#include "cv6_probe.h"\n#include "scan.h"\n#include "probe.h"')
    s=change(s,'X(progress_deadline)','X(progress_deadline) X(returned) X(return_collision)')
    s=change(s,'(ROOT/"cv6_hooks.h").read_text()', '(ROOT.parent/"C_v6/cv6_hooks.h").read_text() + (ROOT/"monitor.h").read_text()')
    s=change(s,'(ROOT/"cv6_probe.h").read_text()}', '(ROOT.parent/"C_v6/cv6_probe.h").read_text(), "scan.h":(ROOT/"scan.h").read_text(), "probe.h":(ROOT/"probe.h").read_text()}')
    s=change(s,'record_all_agents(env);','vehicle_returns(env); record_all_agents(env);')
    s=change(s,'"-flto",','"-flto=1",')
    put('cv6_env.py',s)


def compile_native():
    BUILD.mkdir(parents=True,exist_ok=True)
    with (BUILD/'private.lock').open('a+') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        generate()
        for name in ('binding','native_state'):
            ext=sysconfig.get_config_var('EXT_SUFFIX') if name=='binding' else '.so'
            dest=BUILD/(name+ext)
            files=[BUILD/'drive.h',BUILD/(name+'.c'), SRC.parent/'env_binding.h', SRC.parent/'env_config.h', Path(__file__)]
            if dest.exists() and dest.stat().st_mtime_ns>max(p.stat().st_mtime_ns for p in files):
                continue
            flags='gcc -shared -O2 -fPIC -fwrapv -DNDEBUG -fopenmp -fvisibility=hidden -ffunction-sections -fdata-sections -Wl,--gc-sections -Wl,-Bsymbolic-functions -Wno-implicit-function-declaration'.split()
            for p in (BUILD,SRC,SRC.parent,RAY/'include',sysconfig.get_path('include'),np.get_include()):
                flags.extend(['-I',str(p)])
            tmp=dest.with_suffix('.so.part')
            subprocess.run(flags+[str(files[1]),str(PUFFER/'inih-r62/ini.c'),str(RAY/'lib/libraylib.a'),'-lm','-o',str(tmp)],check=True)
            tmp.replace(dest)

if __name__=='__main__': compile_native()
