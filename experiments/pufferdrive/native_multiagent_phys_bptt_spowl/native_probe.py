"""Build a local observation-only bridge for pre-respawn state measurements."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import subprocess
import sysconfig

import numpy as np

from experiment_io import OUT, DenseBatch
from mixed_env import CAP, PTR, PUFFER, TripStep
from native_reward_env import B, NATIVE, HEADER, LocalStepper


PROBE = r"""
static _Thread_local float *probe_motion;
static _Thread_local float *probe_scene;
static _Thread_local float *probe_obs;
static _Thread_local float *probe_scratch;
static _Thread_local int probe_slot;

static void read_motion(Drive *env, int slot, float *motion) {
    Entity *e=&env->entities[env->active_agent_indices[slot]];
    motion[0]=e->x; motion[1]=e->y; motion[2]=e->heading; motion[3]=e->vx; motion[4]=e->vy;
    motion[5]=e->heading_x; motion[6]=e->heading_y; motion[7]=e->goal_position_x; motion[8]=e->goal_position_y;
    motion[9]=(float)getGridIndex(env,e->x,e->y);
}
static void phys_moved(Drive *env) {
    if (probe_motion) read_motion(env,probe_slot,probe_motion);
}
static void phys_before_respawn(Drive *env) {
    if (!probe_motion) return;
    // The regular C observations are generated again by c_step. The shadow
    // has separate output memory and shares the same read-only scene data.
    Drive shadow=*env;
    shadow.observations=probe_scratch;
    compute_observations(&shadow);
    memcpy(probe_obs,probe_scratch+probe_slot*1121,1121*sizeof(float));
    // Restore incoming physical velocity if the goal handler cleared it.
    float vx=probe_motion[3], vy=probe_motion[4];
    probe_obs[2]=copysignf(hypotf(vx,vy),vx*probe_motion[5]+vy*probe_motion[6])/MAX_SPEED;
    probe_scene[0]=(float)env->timestep;
}

"""

READ = r"""
API void phys_state(Drive *env, int slot, float *out, int *partners) {
    read_motion(env,slot,out);
    Entity *ego=&env->entities[env->active_agent_indices[slot]];
    int n=0;
    for (int j=0;j<MAX_AGENTS;j++) {
        int index=-1;
        if (j<env->active_agent_count) index=env->active_agent_indices[j];
        else if (j<env->num_actors && env->static_agent_count>0)
            index=env->static_agent_indices[j-env->active_agent_count];
        if (index==-1) continue;
        Entity *other=&env->entities[index];
        if (other->type>3) break;
        if (index==env->active_agent_indices[slot] || ego->respawn_timestep!=-1 || other->respawn_timestep!=-1)
            continue;
        float dx=other->x-ego->x,dy=other->y-ego->y;
        if (dx*dx+dy*dy>2500.0f) continue;
        if (n<31) partners[n++]=other->id;
    }
    for (;n<31;n++) partners[n]=-1;
}
"""


def replace(text, old, new):
    if text.count(old)!=1:
        raise ValueError(f"Expected one native instrumentation hook {old!r}")
    return text.replace(old,new)


@lru_cache(maxsize=1)
def library():
    build=OUT/"build"
    dest=build/"phys_probe.so"
    src=PUFFER/"pufferlib/ocean/drive"
    inputs=(Path(__file__),B/"build/drive_observed.h",B/"ddr_bridge.c",NATIVE/"native_batch.c",HEADER)
    if not dest.exists() or dest.stat().st_mtime < max(x.stat().st_mtime for x in inputs):
        drive=(B/"build/drive_observed.h").read_text()
        drive=replace(drive,"\nvoid c_step(Drive *env) {","\n"+PROBE+"\nvoid c_step(Drive *env) {")
        drive=replace(drive,"    // Compute rewards\n","    phys_moved(env);\n    // Compute rewards\n")
        drive=replace(drive,"    record_target(env);","    phys_before_respawn(env);\n    record_target(env);")
        (build/"drive_observed.h").write_text(drive)
        (build/"native_batch.c").write_text((NATIVE/"native_batch.c").read_text())
        source=(B/"ddr_bridge.c").read_text()
        source=replace(source,"float *components, float *checks) {",
                       "float *components, float *checks, float *motion, float *marker, float *post, float *scratch) {")
        source=replace(source,"        ddr_watch=&w;",
                       "        ddr_watch=&w;\n        probe_slot=k; probe_motion=motion+10*i; probe_scene=marker+i;\n"
                       "        probe_obs=post+1121*i; probe_scratch=scratch+1121*MAX_AGENTS*i;")
        source=replace(source,"        ddr_watch=NULL;","        ddr_watch=NULL; probe_motion=NULL;")
        (build/"phys_observer.c").write_text(source+READ)
        ray=PUFFER/"raylib-5.5_linux_amd64"
        cmd=["gcc","-O2","-flto","-fPIC","-fwrapv","-DNDEBUG","-shared","-fopenmp",
             "-fvisibility=hidden","-ffunction-sections","-fdata-sections","-Wl,--gc-sections",
             "-Wl,-Bsymbolic-functions","-Wno-unused-result","-Wno-implicit-function-declaration"]
        for inc in (build,B,NATIVE,HEADER.parent,src,ray/"include",sysconfig.get_path("include")):
            cmd.extend(["-I",str(inc)])
        temp=dest.with_suffix(".tmp")
        subprocess.run(cmd+[str(build/"phys_observer.c"),str(ray/"lib/libraylib.a"),"-lm","-o",str(temp)],check=True)
        temp.replace(dest)
    lib=ct.CDLL(str(dest))
    lib.step_ddr.argtypes=[ct.POINTER(PTR),ct.c_int,PTR,PTR,ct.c_int,PTR,ct.POINTER(TripStep),ct.c_int]+[PTR]*8
    lib.step_ddr.restype=None
    lib.phys_state.argtypes=[PTR,ct.c_int,PTR,PTR]
    lib.phys_state.restype=None
    return lib


class ProbeStepper(LocalStepper):
    def __init__(self, prior, count):
        self.__dict__.update(prior.__dict__)
        self.probe=library()
        self.motion=np.zeros((count,10),np.float32)
        self.marker=np.zeros(count,np.float32)
        self.post=np.zeros((count,1121),np.float32)
        self.scratch=np.zeros((count,CAP,1121),np.float32)
        self.record=True

    def step_scenes(self,*args):
        self.marker.fill(0)
        if not self.record:
            return super().step_scenes(*args)
        self.probe.step_ddr(*args,ct.byref(self.params),self.life.ctypes.data,self.components.ctypes.data,
                            self.checks.ctypes.data,self.motion.ctypes.data,self.marker.ctypes.data,
                            self.post.ctypes.data,self.scratch.ctypes.data)


class ProbeBatch(DenseBatch):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        assert self.width==1121
        self.lib=self.dense=ProbeStepper(self.dense,self.size)

    def measure(self, lanes):
        state=np.zeros((self.size,10),np.float32)
        ids=np.full((self.size,31),-1,np.int32)
        for i in lanes:
            self.dense.probe.phys_state(self.ptrs[i],self.targets[i],state[i].ctypes.data,ids[i].ctypes.data)
        return state,ids
