"""Process-local activation of the common vehicle allocator, binding, step and restore."""
import ctypes as ct
import importlib.util
import json
from pathlib import Path
import sys
from functools import lru_cache
from types import FunctionType
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
sys.modules.setdefault('vehicle_v1.env',sys.modules[__name__])
sys.modules.setdefault('env',sys.modules[__name__])
from vehicle_v1.build_vehicle import ROOT, BUILD, SRC, SP, common, compile_native
compile_native()

def load(name, file):
    if name in sys.modules:
        if Path(sys.modules[name].__file__).resolve()!=file:
            raise RuntimeError(f'Load vehicle_v1.env first, before {name}: {sys.modules[name].__file__}')
        return sys.modules[name]
    spec=importlib.util.spec_from_file_location(name,file)
    module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module
    spec.loader.exec_module(module)
    return module

import pufferlib.ocean.drive as package
package.binding=load(package.__name__+'.binding',next(BUILD.glob('binding.*.so')))
package.drive=load(package.__name__+'.drive',BUILD/'drive.py')
snapshots=load('snapshots',BUILD/'snapshots.py')
native=load('all_agents_env',BUILD/'all_agents_env.py')
cv6_env=load('cv6_env',BUILD/'cv6_env.py')
_private_bridge=FunctionType(cv6_env.cv6_bridge.__wrapped__.__code__,
                             {**vars(cv6_env),'ROOT':ROOT,'BUILD':BUILD})
active_count=native.active_count_all

@lru_cache(maxsize=1)
def bridge():
    install()
    lib, params, cols=_private_bridge()
    for name,sig in [('vehicle_reset',[ct.c_void_p,ct.c_void_p]),('vehicle_dump',[ct.c_void_p,ct.c_void_p]),
                     ('vehicle_pause',[ct.c_void_p,ct.c_int,ct.c_int]),('vehicle_layout',[ct.c_int])]:
        func=getattr(lib,name)
        func.argtypes=sig
        func.restype=ct.c_int if name!='vehicle_pause' else None
    return lib,params,cols

def install():
    cv6_env.ROOT=ROOT
    cv6_env.BUILD=BUILD
    cv6_env.cv6_bridge=bridge
    common.CACHE_DIR=ROOT/'build/cache'
    common.ensure_cache_env()

install()
class VehicleEnv(cv6_env.CV6Env):
    def __init__(self,*args,**kwargs):
        install()
        self.meter=dict(opened=0,reset_collision=0,reset_offroad=0,unknown_start=0,returned=0,return_collision=0)
        super().__init__(*args,**kwargs)
        assert self.cfg['control_mode']=='control_vehicles' and self.cfg['init_mode']=='create_all_valid'
    def open(self,i,map_id=None):
        if not hasattr(self,'reset_events'):
            self.reset_events=np.zeros((self.size,self.cap),np.int32)
        if map_id is None and not self.evaluation: map_id=self._next_map()
        super().open(i,map_id)
        self.reset_events[i].fill(0)
        n=self.lib.vehicle_reset(self.ptrs[i],self.reset_events[i].ctypes.data)
        if n<0: raise RuntimeError(f'Invalid motor vehicle on map {self.maps[i]}, tracks={self.track_ids[i]}')
        if not self._restoring:
            self.meter['opened']+=1
            self.meter['unknown_start']+=n
            self.meter['reset_collision']+=int((self.reset_events[i]==1).sum())
            self.meter['reset_offroad']+=int((self.reset_events[i]==2).sum())
    def dump(self,i=0):
        rows=np.empty((self.cap,24),np.float64)
        n=self.lib.vehicle_dump(self.ptrs[i],rows.ctypes.data)
        return rows[:n].copy()
    def _finish_step(self,enabled):
        out=super()._finish_step(enabled)
        for name in ('returned','return_collision'):
            out[name]=self.components[...,self.ix[name]].copy()
            self.meter[name]+=int(out[name].sum())
        return out
    def save(self):
        state=super().save()
        state['vehicle_v1']=(self.reset_events.copy(),self.meter.copy())
        return state
    def restore(self,state):
        events,meter=state['vehicle_v1']
        super().restore(state)
        self.reset_events[:]=events
        self.meter=meter.copy()
    def sampling_summary(self):
        return dict(super().sampling_summary(),vehicle_v1=self.meter.copy())

def paths():
    lib,_,cols=bridge()
    return dict(source=str(SRC/'drive.h'),binding=package.binding.__file__,bridge=lib._name,
                allocator=native.__file__,snapshot=snapshots.lib._name,drive=package.drive.__file__,
                sizes=[lib.vehicle_layout(i) for i in (0,1)],cols=len(cols))
if __name__=='__main__':
    print(json.dumps(paths(),indent=2))
