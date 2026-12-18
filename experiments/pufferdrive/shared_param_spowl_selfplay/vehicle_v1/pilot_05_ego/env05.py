"""Evaluation-only, single-SDC process. Never import into the training interpreter."""
import ctypes as ct
from pathlib import Path
import sys
import numpy as np
from build05 import ROOT, BUILD, change

if 'vehicle_v1.env' in sys.modules:
    raise RuntimeError('Start a new process for SDC playback, without self-play bindings')
# Keep the original Python ABI, ctypes definitions and loaders. The SDC-only
# process uses private native code for count, create, step, reset and snapshots.
template = ROOT.parent/'env.py'
source = change(template.read_text(), 'from vehicle_v1.build_vehicle import', 'from build05 import')
source = change(source, "    cv6_env.ROOT=ROOT", "    cv6_env.ROOT=ROOT.parent")
source = change(source, "self.cfg['control_mode']=='control_vehicles'", "self.cfg['control_mode']=='control_sdc_only'")
exec(compile(source, str(template), 'exec'))
import vehicle_v1
vehicle_v1.env = sys.modules[__name__]
_Base = VehicleEnv


class VehicleEnv(_Base):
    def __init__(self, *args, **kwargs):
        if not kwargs.get('evaluation') or kwargs.get('condition_mode', 'default') != 'default' or kwargs.get('map_ids') is None:
            raise ValueError('SDC playback requires explicit scenarios in default evaluation mode')
        lib, _, _ = bridge()
        lib.ego05_motion.argtypes = [ct.c_void_p, ct.c_int, ct.c_void_p]
        lib.ego05_motion.restype = ct.c_int
        lib.ego05_roster.argtypes = [ct.c_void_p, ct.c_void_p]
        lib.ego05_roster.restype = ct.c_int
        super().__init__(*args, **kwargs)
        assert self.network is None and self.max_steps == 90 and self.cfg['goal_radius'] == 2.
        assert self.cfg['dt'] == .1 and self.cfg['init_mode']=='create_all_valid'

    def open(self, i, map_id=None):
        if map_id is None:
            raise ValueError('Implicit replacement of a WOMD scene is forbidden')
        super().open(i, map_id)
        if not hasattr(self, 'origin'):
            self.origin = np.empty((self.size, 2), np.float32)
        layout = self.layouts[i]
        count = self.lib.ego05_roster(self.ptrs[i], self.origin[i].ctypes.data)
        if not (layout.active == 1 and layout.slot == 0 and self.active_mask[i].sum() == 1
                and layout.sdc_index == layout.entity_index and layout.entity_type == 1
                and count == layout.expert and not len(self.background[i])):
            raise ValueError(f'Invalid SDC or incomplete background replay on {map_id}: {self.identity(i)}')

    def motion(self):
        """Native centered x,y, world-axis vx,vy, heading in radians at the current tick."""
        data = np.empty((self.size,5),np.float32)
        assert self.lib.ego05_motion(self.ptrs, self.size, data.ctypes.data) == self.size
        return data

    def _finish_step(self, enabled):
        out = super()._finish_step(enabled)
        first = self.ix['post_x']
        out['motion'] = self.components[:,0,first:first+5].copy()
        out['steer_rad'] = self.components[:,0,self.ix['steer_rad']].copy()
        return out
