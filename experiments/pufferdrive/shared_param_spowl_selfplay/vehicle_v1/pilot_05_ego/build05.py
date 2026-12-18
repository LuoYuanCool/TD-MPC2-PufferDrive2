"""Private build of the accepted vehicle_v1 native ABI for Human Replay only."""
from pathlib import Path
from types import FunctionType
import sys

ROOT = Path(__file__).resolve().parent
SP = ROOT.parents[1]
BUILD = ROOT/'build/native'
sys.path.insert(0, str(SP))
from vehicle_v1 import build_vehicle as parent

common, SRC = parent.common, parent.SRC
common.CACHE_DIR = ROOT/'build/cache'
common.ensure_cache_env()
change = parent.change

def isolated(fn, **bindings):
    return FunctionType(fn.__code__, dict(vars(parent), BUILD=BUILD, **bindings))


_write = isolated(parent.put)


def put(name, source):
    if name == 'all_agents_env.py':
        # These are the count probe, Drive constructor and runtime layout guard.
        source = change(source, 'CAP, 0, 0, NATIVE_CONFIG', 'CAP, 3, 0, NATIVE_CONFIG')
        source = source.replace('"control_vehicles"', '"control_sdc_only"')
        source = change(source, 'env.control_mode != 0', 'env.control_mode != 3')
    elif name == 'drive.h':
        # Native SDC is admitted even within the target radius. Reject missing
        # or invalid SDC during the probe, before native Drive construction.
        source = change(source, '    if (sdc_index >= 0) {', '''    if (env->control_mode == CONTROL_SDC_ONLY) {
        if (sdc_index < 0 || sdc_index >= env->num_objects) return;
        const Entity *sdc = env->entities + sdc_index;
        if (sdc->type != VEHICLE || !sdc->traj_valid || sdc->array_size <= env->init_steps
              || !sdc->traj_valid[env->init_steps]) return;
    }
    if (sdc_index >= 0) {''')
        # vehicle_v1's explicit second pass registers all admitted traffic
        # exactly once irrespective of the previous expert marker.
        assert 'expert_static_agent_indices[env->expert_static_agent_count++]=i;' in source
    elif name == 'cv6_env.py':
        source = change(source, 'BUILD = ROOT / "build/native"', f'BUILD = Path({str(BUILD)!r})')
        source = change(source, 'X(return_collision)', 'X(return_collision) X(post_x) X(post_y) X(post_vx) X(post_vy) X(post_heading) X(steer_rad)')
        source = change(source, '(ROOT.parent/"C_v6/cv6_hooks.h").read_text()', '''sub((ROOT.parent/"C_v6/cv6_hooks.h").read_text(), "    row[DDR_v0]=life->v0;", """
    row[DDR_post_x]=ego->x;
    row[DDR_post_y]=ego->y;
    row[DDR_post_vx]=ego->vx;
    row[DDR_post_vy]=ego->vy;
    row[DDR_post_heading]=ego->heading;
    row[DDR_steer_rad]=steering;
    row[DDR_v0]=life->v0;""")''')
        source = change(source, '"scan.h":(ROOT/"scan.h").read_text()', '"scan.h":(ROOT/"scan.h").read_text().replace("CONTROL_VEHICLES", "CONTROL_SDC_ONLY")')
        source = change(source, '"probe.h":(ROOT/"probe.h").read_text()', '"probe.h":(ROOT/"probe.h").read_text() + (BUILD.parents[1]/"ego05.h").read_text()')
    return _write(name, source)


compile_native = isolated(parent.compile_native, generate=isolated(parent.generate, put=put),
                          __file__=__file__)
if __name__ == '__main__':
    compile_native()
