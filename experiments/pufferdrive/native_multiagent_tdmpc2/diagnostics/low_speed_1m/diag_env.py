import ctypes as ct
from functools import lru_cache
import subprocess
from context import *

def repl(s,old,new):
    if s.count(old)!=1: raise RuntimeError(old)
    return s.replace(old,new)

@lru_cache(maxsize=1)
def observer():
    folder=OUT/'build'
    ray=PUFFER/'raylib-5.5_linux_amd64'
    header=(RUN/'build/drive_observed.h').read_text()
    header=repl(header,'#include "native_hooks.h"','#include "native_hooks.h"\n#include "observe.h"')
    header=repl(header,'    // Compute rewards\n','    measure_motion(env);\n    // Compute rewards\n')
    header=repl(header,'    record_target(env);','    measure_events(env);\n    record_target(env);')
    (folder/'diagnostic_drive.h').write_text(header)
    src=(RUN/'native_batch.c').read_text().replace('#include "drive_observed.h"','#include "diagnostic_drive.h"')
    src=repl(src,'        c_step(env);','        records=observations_out+i*MAX_AGENTS*OBS_FIELDS; target_index=k;\n        measure_before(env);\n        c_step(env);')
    src+='\nAPI void measure_into(float *out){observations_out=out;}\n'
    (folder/'diag.c').write_text(src)
    so=folder/'diag.so'
    if not so.exists() or so.stat().st_mtime<max((OUT/'observe.h').stat().st_mtime,Path(__file__).stat().st_mtime):
        subprocess.run(['gcc','-O2','-flto','-fPIC','-fwrapv','-shared','-fopenmp','-fvisibility=hidden',
            '-ffunction-sections','-fdata-sections','-Wl,--gc-sections','-Wl,-Bsymbolic-functions',
            '-Wno-implicit-function-declaration','-I',str(RUN),'-I',str(OUT),'-I',str(PUFFER/'pufferlib/ocean/drive'),
            '-I',str(ray/'include'),str(folder/'diag.c'),str(ray/'lib/libraylib.a'),'-lm','-o',str(so)],check=True)
    lib=ct.CDLL(str(so))
    lib.step_scenes.argtypes=[ct.POINTER(PTR),ct.c_int,PTR,PTR,ct.c_int,PTR,ct.POINTER(TripStep),ct.c_int]
    lib.step_scenes.restype=None
    lib.measure_into.argtypes=[PTR];lib.measure_into.restype=None
    lib.target_layout.argtypes=[PTR,ct.c_void_p]
    return lib

class DiagnoseBatch(MixedBatch):
    def __init__(self,*args,bg_mode='mean',**kwargs):
        super().__init__(*args,**kwargs)
        self.lib=observer()
        self.data=np.zeros((self.size,CAP,21),np.float32)
        self.bg_mode=bg_mode
        self.bg_rng=torch.Generator(device='cuda').manual_seed(SEED+int(self.maps[0]))
    def step(self,a,on):
        self.lib.measure_into(self.data.ctypes.data)
        return super().step(a,on)
    @torch.no_grad()
    def background_actions(self,lanes):
        if self.bg_mode=='mean':
            return super().background_actions(lanes)
        groups=[(i,self.background[i]) for i in lanes if self.background[i].size]
        if not groups:return
        ix=torch.as_tensor(np.concatenate([i*CAP+g for i,g in groups]),device='cuda')
        x=np.concatenate([self.envs[i].observations[g] for i,g in groups])
        state={'lstm_h':self.h[ix],'lstm_c':self.c[ix]}
        dist,_=self.network.forward_eval(torch.as_tensor(x,device='cuda'),state)
        noise=torch.randn(dist.mean.shape,device='cuda',generator=self.bg_rng)
        decision=(dist.mean+dist.log_std.exp()*noise).tanh().cpu().numpy()
        self.h.index_copy_(0,ix,state['lstm_h']); self.c.index_copy_(0,ix,state['lstm_c'])
        k=0
        for i,group in groups:
            self.envs[i].actions[group]=decision[k:k+len(group)]; k+=len(group)
        self.bg_actions+=k
    @torch.no_grad()
    def ppo_targets(self):
        ix=torch.as_tensor(np.arange(self.size)*CAP+self.targets,device='cuda')
        state={'lstm_h':self.h[ix],'lstm_c':self.c[ix]}
        dist,_=self.network.forward_eval(torch.as_tensor(self.obs,device='cuda'),state)
        self.h.index_copy_(0,ix,state['lstm_h']);self.c.index_copy_(0,ix,state['lstm_c'])
        return dist.mean.tanh().cpu().numpy()
    def capture_slot(self,i):
        e=self.envs[i]; lo=i*CAP
        return dict(map_id=int(self.maps[i]),tick=int(self.ticks[i]),native=native_copy(self.ptrs[i]),
                    arrays={key:getattr(e,key).copy() for key in ARRAYS},obs=self.obs[i].copy(),
                    h=self.h[lo:lo+CAP].cpu().clone(),c=self.c[lo:lo+CAP].cpu().clone())
    def restore_slot(self,i,s):
        if self.maps[i]!=s['map_id']:raise ValueError('Wrong native map')
        e=self.envs[i];lo=i*CAP
        native_copy(self.ptrs[i],s['native'])
        for k,a in s['arrays'].items():getattr(e,k)[:]=a
        self.ticks[i]=e.tick=s['tick'];self.obs[i]=s['obs']
        self.h[lo:lo+CAP].copy_(s['h']);self.c[lo:lo+CAP].copy_(s['c'])
