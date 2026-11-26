"""Observe post-motion geometry before the goal branch; return DDR only to the target replay."""
import ctypes as ct
import subprocess
import sys
import sysconfig
from functools import lru_cache
from pathlib import Path

B=Path(__file__).resolve().parent
A=B.parent/"vanilla_offline_a"
sys.path.insert(0,str(A))
from offline_common import BASE, NATIVE, atomic_json, read, np
from mixed_env import MixedBatch, TripStep, PTR, PUFFER
from paths import PROJECT
PARAMS=PROJECT/"tdmpc2/envs/ddr_v1.json"
HEADER=PARAMS.with_name("pufferdrive_ddr_v1.h")

@lru_cache(maxsize=1)
def bridge():
    build=B/"build"; dest=build/"ddr_bridge.so";src=PUFFER/"pufferlib/ocean/drive"
    inputs=(src/"drive.h",NATIVE/"native_batch.c",NATIVE/"native_hooks.h",B/"ddr_bridge.c",B/"ddr_hook.h",HEADER,Path(__file__))
    if not dest.exists() or dest.stat().st_mtime<max(f.stat().st_mtime for f in inputs):
        # Place the original native collector next to the generated header to keep quote-include precedence local.
        (build/"native_batch.c").write_bytes((NATIVE/"native_batch.c").read_bytes())
        text=(src/"drive.h").read_text()
        insert=[
          ("void c_step(Drive *env) {",'#include "native_hooks.h"\n#include "ddr_hook.h"\nvoid c_step(Drive *env) {'),
          ("        if (within_distance && within_speed && !env->entities[agent_idx].current_goal_reached) {",
           "        measure_ddr(env,i,agent_idx,distance_to_goal,within_distance && within_speed && !env->entities[agent_idx].current_goal_reached);\n        if (within_distance && within_speed && !env->entities[agent_idx].current_goal_reached) {"),
          ("env->logs[i].lane_alignment_rate = lane_aligned;\n    }\n","env->logs[i].lane_alignment_rate = lane_aligned;\n    }\n    record_target(env);\n"),
          ("        add_log(env);\n        c_reset(env);","        save_target_observation(env);\n        add_log(env);\n        c_reset(env);")]
        for old,new in insert:
            if text.count(old)!=1:raise RuntimeError("Cannot place the native lifecycle observer")
            text=text.replace(old,new)
        (build/"drive_observed.h").write_text(text)
        ray=PUFFER/"raylib-5.5_linux_amd64";tmp=dest.with_suffix(".tmp")
        cmd=["gcc","-O2","-flto","-fPIC","-fwrapv","-DNDEBUG","-shared","-fopenmp","-fvisibility=hidden",
             "-ffunction-sections","-fdata-sections","-Wl,--gc-sections","-Wl,-Bsymbolic-functions","-Wno-unused-result",
             "-Wno-implicit-function-declaration"]
        for inc in (build,B,NATIVE,HEADER.parent,src,ray/"include",sysconfig.get_path("include")):cmd+=["-I",str(inc)]
        subprocess.run(cmd+[str(B/"ddr_bridge.c"),str(ray/"lib/libraylib.a"),"-lm","-o",str(tmp)],check=True)
        tmp.replace(dest)
    lib=ct.CDLL(str(dest))
    lib.step_ddr.argtypes=[ct.POINTER(PTR),ct.c_int,PTR,PTR,ct.c_int,PTR,ct.POINTER(TripStep),ct.c_int,PTR,PTR,PTR,PTR]
    lib.step_ddr.restype=None;lib.reward_column.argtypes=[ct.c_int];lib.reward_column.restype=ct.c_char_p
    configure=ct.PyDLL(str(dest)).configure_ddr
    configure.argtypes=[ct.py_object,PTR];configure.restype=ct.c_int
    params=ct.create_string_buffer(lib.reward_params_size())
    mapping=read(PARAMS)
    if configure(mapping,ct.byref(params))!=0:raise ValueError("Original DDR parameter loader rejected the mapping")
    cols=tuple(lib.reward_column(i).decode() for i in range(lib.reward_columns()))
    return lib,params,cols

class LocalStepper:
    def __init__(self,original,n):
        self.native=original
        self.lib,self.params,self.cols=bridge()
        self.life_bytes=self.lib.reward_life_size()
        self.life=np.zeros((n,self.life_bytes),dtype=np.uint8)
        self.components=np.zeros((n,len(self.cols)),dtype=np.float32)
        self.checks=np.zeros((n,6),dtype=np.float32)
    def target_layout(self,*args):return self.native.target_layout(*args)
    def step_scenes(self,*args):
        self.lib.step_ddr(*args,ct.byref(self.params),self.life.ctypes.data,self.components.ctypes.data,self.checks.ctypes.data)

class DenseBatch(MixedBatch):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        if self.cfg["goal_behavior"]!=0:raise ValueError("Expected the historical native GOAL_RESPAWN configuration")
        self.dense=LocalStepper(self.lib,self.size);self.lib=self.dense
        self.columns=self.dense.cols
        self.ix={name:i for i,name in enumerate(self.columns)}
        self.component_sum=np.zeros(len(self.columns),np.float64)
        self.measured_steps=0
    def open(self,i,map_id=None):
        super().open(i,map_id)
        if hasattr(self,"dense"):self.dense.life[i].fill(0)
    def step(self,target_actions,enabled):
        next_obs,native_reward,term,trunc=super().step(target_actions,enabled)
        valid=np.asarray(enabled,dtype=bool)
        values=self.dense.components
        if (not np.isfinite(values[valid]).all() or not np.all(self.dense.checks[valid,5]==1)
                or not np.array_equal(values[valid,self.ix["native_reward"]],native_reward[valid])
                or not np.array_equal(self.dense.checks[valid,3],self.stats["reached"][valid])):
            raise RuntimeError("Incomplete pre-respawn reward or native goal mismatch")
        self.component_sum+=values[valid].sum(axis=0,dtype=np.float64)
        self.measured_steps+=int(valid.sum())
        return next_obs,values[:,self.ix["training_reward"]],term,trunc
    def save(self):
        return dict(**super().save(),ddr_lives=self.dense.life.copy(),component_sum=self.component_sum.copy(),measured_steps=self.measured_steps)
    def restore(self,s):
        super().restore(s)
        self.dense.life[:]=s["ddr_lives"]
        self.component_sum[:]=s["component_sum"]
        self.measured_steps=s["measured_steps"]

