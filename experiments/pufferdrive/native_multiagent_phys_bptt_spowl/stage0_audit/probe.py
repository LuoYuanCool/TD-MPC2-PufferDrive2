"""Bounded deterministic collection with C state and collision metadata."""
import ctypes as ct
from functools import lru_cache
import subprocess
import sys
import sysconfig
from time import perf_counter
import numpy as np
import torch

from common_audit import OUT, DATA, EXP, SPOWL, PUFFER, SEED, dump, read, torch_inputs

COLUMNS=("id","type","active","expert","valid","removed","stopped","respawn","collision_state",
         "x","y","heading","vx","vy","width","length","hx","hy","entity_index","mark_as_expert","native_valid")
WIDTH=len(COLUMNS)
ACTORS=32
TICKS=42
MAPS=96
FRAME=r"""
API void audit_frame(Drive *env, int slot, double *out, int *slots) {
    int target=env->active_agent_indices[slot];
    Entity *ego=&env->entities[target];
    for (int i=0;i<31;++i) slots[i]=-1;
    for (int i=0;i<32;++i) out[i*21+18]=-1;
    int n=0, blocked=0, seen=0;
    for (int j=-1;j<MAX_AGENTS;++j) {
        int ix=j<0 ? target : audit_actor(env,j);
        if (ix<0 || (j>=0 && ix==target)) continue;
        Entity *q=&env->entities[ix];
        if (q->type>3) {blocked=1;continue;}
        int expert=0;
        for (int k=0;k<env->expert_static_agent_count;++k) {
            if (env->expert_static_agent_indices[k]==ix) {expert=1;break;}
        }
        double row[21]={q->id,q->type,q->active_agent,expert,q->x!=INVALID_POSITION,q->removed,
            q->stopped,q->respawn_timestep,q->collision_state,q->x,q->y,q->heading,q->vx,q->vy,
            q->width,q->length,q->heading_x,q->heading_y,ix,q->mark_as_expert,q->valid};
        memcpy(out+21*n,row,sizeof(row));
        if (j>=0 && !blocked && ego->respawn_timestep==-1 && q->respawn_timestep==-1) {
            float dx=q->x-ego->x,dy=q->y-ego->y;
            if (!(dx*dx+dy*dy>2500.f)) slots[seen++]=q->id;
        }
        ++n;
    }
}
"""

def replace(text,a,b):
    if text.count(a)!=1:
        raise ValueError(a)
    return text.replace(a,b)


@lru_cache(maxsize=1)
def build():
    root=OUT/"build"
    dest=root/"observer.so"
    native=EXP/"native_multiagent_tdmpc2"
    original=native/"build/drive_observed.h"
    source=native/"native_batch.c"
    if not original.is_file():
        raise FileNotFoundError(f"Existing native header required: {original}")
    text=original.read_text()
    text=replace(text,"\nint collision_check(", "\n"+(OUT/"observer.c").read_text()+"\nint collision_check(")
    line="        car_collided_with_index = collision_check(env, agent_idx);"
    text=replace(text,line,line+"\n        audit_collision(env, agent_idx, car_collided_with_index);")
    c=source.read_text()
    c=replace(c,"int width, float *next, TripStep *stats, int threads) {",
              "int width, float *next, TripStep *stats, int threads, int *contacts) {")
    c=replace(c,"        c_step(env);","        audit_target=env->active_agent_indices[k];\n"
              "        audit_contact=contacts+2*i;\n        c_step(env);\n        audit_contact=NULL;")
    (root/"drive_observed.h").write_text(text)
    (root/"observer.c").write_text(c+FRAME)
    ray=PUFFER/"raylib-5.5_linux_amd64"
    cmd=["gcc","-O2","-shared","-fPIC","-fwrapv","-DNDEBUG","-fopenmp","-fvisibility=hidden",
         "-ffunction-sections","-fdata-sections","-Wl,--gc-sections","-Wl,-Bsymbolic-functions",
         "-Wno-implicit-function-declaration"]
    for p in (root,native,PUFFER/"pufferlib/ocean/drive",ray/"include",sysconfig.get_path("include")):
        cmd.extend(["-I",str(p)])
    subprocess.run(cmd+[str(root/"observer.c"),str(ray/"lib/libraylib.a"),"-lm","-o",str(dest)],check=True)
    from mixed_env import PTR,TripStep,Layout
    so=ct.CDLL(str(dest))
    so.target_layout.argtypes=[PTR,ct.POINTER(Layout)]
    so.audit_frame.argtypes=[PTR,ct.c_int,PTR,PTR]
    so.audit_frame.restype=None
    so.step_scenes.argtypes=[ct.POINTER(PTR),ct.c_int,PTR,PTR,ct.c_int,PTR,ct.POINTER(TripStep),ct.c_int,PTR]
    so.step_scenes.restype=None
    return so


class Observer:
    def __init__(self,n):
        self.dll=build()
        self.target_layout=self.dll.target_layout
        self.contacts=np.full((n,2),-1,np.int32)

    def step_scenes(self,*args):
        self.contacts.fill(-1)
        self.dll.step_scenes(*args,self.contacts.ctypes.data)

    def frame(self,env,i):
        a=np.zeros((ACTORS,WIDTH),np.float64)
        slots=np.empty(ACTORS-1,np.int32)
        self.dll.audit_frame(env.ptrs[i],env.targets[i],a.ctypes.data,slots.ctypes.data)
        return a,slots


@torch.no_grad()
def collect():
    state,io=torch_inputs()
    from continue_training import construction
    from mixed_env import MixedBatch,NATIVE_CONFIG,active_count
    from spowl_agent import initialize
    initialize()
    cfg,agent=construction(state,read(OUT.parent/"configs/calibrated_phys_params.json"),"both",0.,False,compile=False)
    agent.model.eval().requires_grad_(False)
    excluded={r["scenario_id"] for r in read(SPOWL/"evaluations/full_spowl/step-10000000.json")["scenarios"]}
    order=np.random.default_rng(SEED).permutation(10_000)
    order=iter(int(m) for m in order if active_count(cfg.drive_map_dir,int(m))>0)
    observer=Observer(16)
    network=None
    rows=[]
    seen=set()
    began=perf_counter()
    for group in range(8):
        ids=[next(order) for _ in range(16)]
        env=MixedBatch(cfg.drive_map_dir,16,SEED+group*16,cfg.drive_workers,map_ids=ids,network=network)
        network=env.network
        env.lib=observer
        origins=[env.identity(i) for i in range(env.size)]
        active=np.array([r["scenario_id"] not in excluded and r["scenario_id"] not in seen for r in origins])
        packed=[]
        for i in range(env.size):
            p=dict(obs=[],world=[],slot=[],action=[],event=[],term=[],trunc=[],contact=[])
            packed.append(p)
            if active[i]:
                a,slot=observer.frame(env,i)
                p["obs"].append(env.obs[i].copy())
                p["world"].append(a)
                p["slot"].append(slot)
        try:
            for t in range(TICKS):
                if not active.any():break
                obs=torch.as_tensor(env.obs,device=agent.device)
                z=agent.model.encode(obs,None)
                action=agent.model._pi(z).chunk(2,-1)[0].tanh().cpu().numpy()
                _,_,term,trunc=env.step(action,active)
                for i in np.flatnonzero(active):
                    p=packed[i]
                    p["action"].append(action[i].copy())
                    event=int(env.stats["event"][i])
                    p["event"].append(event)
                    p["term"].append(bool(term[i]))
                    p["trunc"].append(bool(trunc[i]))
                    p["contact"].append(observer.contacts[i].copy())
                    a,slot=observer.frame(env,i)
                    p["obs"].append(env.obs[i].copy())
                    p["world"].append(a)
                    p["slot"].append(slot)
                active &= ~(term|trunc)
        finally:
            env.close()
        for origin,p in zip(origins,packed,strict=True):
            if not p["action"]:continue
            key=origin["scenario_id"]
            if key in seen:continue
            seen.add(key)
            path=DATA/f"probe_{len(rows):03}.npz"
            np.savez_compressed(path,**{k:np.asarray(v) for k,v in p.items()})
            rows.append(dict(**origin,transitions=len(p["action"]),file=path.name))
        elapsed=perf_counter()-began
        print(f"Native probe: {len(rows)} training scenes, {elapsed:.2f}s",flush=True)
        if len(rows)>=MAPS or elapsed>100.:break
    assert 64<=len(rows)<=128 and not seen&excluded and elapsed<=120.
    h=NATIVE_CONFIG["env"]
    dump(DATA/"probe_manifest.json",dict(seed=SEED,episode_cap=TICKS,world_columns=COLUMNS,
         seconds=elapsed,scenes=rows,excluded_fixed_scenes=len(excluded),
         dt=h["dt"],action_scale=[4.,1.],training_map_dir=cfg.drive_map_dir,ego_policy="10M deterministic Actor tanh(mean)",
         background="original frozen deterministic PPO, native recurrent state"))


if __name__=="__main__":
    collect()
