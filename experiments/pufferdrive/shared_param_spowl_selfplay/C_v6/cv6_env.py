"""C_v6 observer: native first-life self-play with task time and per-vehicle DDR-v4."""
import ctypes as ct
import fcntl
from functools import lru_cache
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT.parent) not in sys.path:
    sys.path.insert(0, str(ROOT.parent))
import common_sp
if os.environ.get("TORCHINDUCTOR_CACHE_DIR"):
    common_sp.CACHE_DIR = Path(os.environ["TORCHINDUCTOR_CACHE_DIR"])
from C_v4 import environment as cv4
from C_v4.environment import native, sub
from all_agents_env import PTR, Layout, TripStepAll, PUFFER, DDR_PARAMS_PATH, read

ROUTES = ("DDR-v3", "Global", "Deadline")
BUILD = ROOT / "build/native"


def _header():
    source = native.DDR_HEADER_PATH.read_text()
    source = sub(source, "DDR_PARAMS(DDR_MEMBER) } DDRParams;", "DDR_PARAMS(DDR_MEMBER) int route, rescore; } DDRParams;")
    extra = ("X(flow_alignment) X(forward_projection) X(displacement) X(nearest_lead_gap) X(scene_reset) "
             "X(v0) X(v_base) X(v_free) X(p_max) X(raw_progress) X(accel_mps2) "
             "X(drive_v3) X(drive_global) X(drive_deadline) X(speed_v3) X(speed_global) X(speed_deadline) "
             "X(progress_v3) X(progress_global) X(progress_deadline)")
    source = sub(source, "X(longitudinal_jerk) X(steering_change)",
                 "X(longitudinal_jerk) X(steering_change) " + extra)
    source = sub(source, "float *min_ttc, float *lead_limit)",
                 "float *min_ttc, float *lead_limit, float *nearest_gap, const Entity *frame, int slot)")
    source = sub(source, "*min_ttc = INFINITY;", "*min_ttc = INFINITY;\n    *nearest_gap = INFINITY;")
    source = sub(source, "const Entity *other = &env->entities[env->expert_static_agent_indices[i]];",
                 "if (i == slot) continue;\n        const Entity *other = &frame[i];")
    source = sub(source, "float front_speed = ", "*nearest_gap = fminf(*nearest_gap, gap);\n        float front_speed = ")
    source = sub(source, "DDRHistory *history, float *v)", "DDRHistory *history, float *v, const Entity *frame, int slot)")
    source = sub(source, "ttc, lead;", "ttc, lead, gap;")
    source = sub(source, "vy, &ttc, &lead);", "vy, &ttc, &lead, &gap, frame, slot);")
    first = source.index("    /* GOAL_STOP")
    last = source.index("    float speed = hypotf", first)
    source = source[:first] + "    float vx = ego->vx, vy = ego->vy;  /* pre-clear snapshot */\n" + source[last:]
    source = sub(source, "float progress = clip((prev->distance - distance) / p->progress_scale_m, -1, 1);",
                 """float raw = (prev->distance - distance) / p->progress_scale_m;
    float p_max = p->route == 0 ? 1.f : clip(reference * env->dt / p->progress_scale_m, 0.f, 3.75f);
    float progress = clip(raw, p->route == 0 ? -1.f : -3.75f, p_max);""")
    source = sub(source, "v[DDR_progress] = progress;", """v[DDR_progress] = progress;
    v[DDR_flow_alignment] = lane.lane >= 0 ? lane.alignment : 0;
    v[DDR_forward_projection] = vx * ego->heading_x + vy * ego->heading_y;
    v[DDR_displacement] = hypotf(ego->x-prev->x, ego->y-prev->y);
    v[DDR_nearest_lead_gap] = isfinite(gap) ? gap : -1;
    v[DDR_accel_mps2] = accel;
    v[DDR_v_free] = p->free_speed_mps;
    v[DDR_p_max] = p_max;
    v[DDR_raw_progress] = raw;""")
    return source


def _bridge_source():
    c = (native.BRIDGE_DIR / "ddr_bridge_all.c").read_text()
    c = sub(c, "        c_step(env);", "        cv6_scene_reset = 0;\n        c_step(env);")
    c = sub(c, "            st->reward = env->rewards[s];",
            "            comp[(size_t)s * DDR_COUNT + DDR_scene_reset] = cv6_scene_reset;\n            st->reward = env->rewards[s];")
    c = sub(c, "                c[2] = 1.0f;", """
                life->v0=hypotf(e->vx,e->vy);
                life->v_base=cv6_initial(distance,env->goal_radius,
                             env->dt*(env->episode_length-env->init_steps-1),life->v0);
                c[2] = 1.0f;""")
    return c + """
API void cv6_options(DDRParams *p,int route,int rescore) {
    p->route=route;
    p->rescore=rescore;
}
API void cv6_bases(Drive *env,int cap,float *speeds,float *bases) {
    float full_time=env->dt*(env->episode_length-env->init_steps-1);
    for (int s=0;s<cap;++s) {
        if(s>=env->active_agent_count) {
            speeds[s]=bases[s]=0.f;
            continue;
        }
        const Entity *e=&env->entities[env->active_agent_indices[s]];
        float distance=hypotf(e->goal_position_x-e->x,e->goal_position_y-e->y);
        speeds[s]=hypotf(e->vx,e->vy);
        bases[s]=cv6_initial(distance,env->goal_radius,full_time,speeds[s]);
    }
}
#include "cv6_probe.h"
"""


def _compile():
    src = PUFFER / "pufferlib/ocean/drive"
    drive = (src / "drive.h").read_text()
    drive = sub(drive, "void c_step(Drive *env) {",
                '#include "native_hooks_all.h"\n#include "cv6_hooks.h"\nvoid c_step(Drive *env) {')
    drive = sub(drive, "    // Compute rewards\n    for (int i = 0; i < env->active_agent_count; i++) {",
                "    cv6_capture_motion(env);\n    // Compute rewards\n    for (int i = 0; i < env->active_agent_count; i++) {")
    goal = "        if (within_distance && within_speed && !env->entities[agent_idx].current_goal_reached) {"
    drive = sub(drive, goal,
                "        measure_ddr_all(env,i,agent_idx,distance_to_goal,"
                "within_distance && within_speed && !env->entities[agent_idx].current_goal_reached);\n" + goal)
    log = "env->logs[i].lane_alignment_rate = lane_aligned;\n    }\n"
    drive = sub(drive, log, log + "    record_all_agents(env);\n")
    drive = sub(drive, "        add_log(env);\n        c_reset(env);",
                "        save_all_observations(env);\n        add_log(env);\n        c_reset(env);")
    hook = (native.BRIDGE_DIR / "native_hooks_all.h").read_text()
    hook = sub(hook, "static void save_all_observations(Drive *env) {",
               "static _Thread_local int cv6_scene_reset = 0;\nstatic void save_all_observations(Drive *env) {\n    cv6_scene_reset = 1;")
    inputs = {"drive_observed_all.h":drive, "native_hooks_all.h":hook, "pufferdrive_ddr_v1.h":_header(),
              "ddr_bridge_all.c":_bridge_source(), "cv6_hooks.h":(ROOT/"cv6_hooks.h").read_text(),
              "cv6_probe.h":(ROOT/"cv6_probe.h").read_text()}
    for filename, content in inputs.items():
        dest = BUILD / filename
        if not dest.exists() or dest.read_text() != content:
            dest.write_text(content)
    dest = BUILD/"ddr_bridge_all.so"
    if not dest.exists() or dest.stat().st_mtime_ns < max((BUILD/file).stat().st_mtime_ns for file in inputs):
        ray = PUFFER / "raylib-5.5_linux_amd64"
        tmp = dest.with_suffix(".tmp")
        cmd = [
            "gcc", "-O2", "-flto", "-fPIC", "-fwrapv", "-DNDEBUG", "-shared", "-fopenmp",
            "-fvisibility=hidden", "-ffunction-sections", "-fdata-sections",
            "-Wl,--gc-sections", "-Wl,-Bsymbolic-functions",
            "-Wno-unused-result", "-Wno-implicit-function-declaration",
        ]
        for inc in (BUILD, src, ray / "include", sysconfig.get_path("include")):
            cmd += ["-I", str(inc)]
        subprocess.run(cmd + [str(BUILD/"ddr_bridge_all.c"), str(ray/"lib/libraylib.a"), "-lm", "-o", str(tmp)], check=True)
        tmp.replace(dest)
    return dest


@lru_cache(maxsize=1)
def cv6_bridge():
    BUILD.mkdir(parents=True, exist_ok=True)
    with (BUILD/"build.lock").open("a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        dest = _compile()
    lib = ct.CDLL(str(dest))
    lib.controllable_count.argtypes = [ct.c_char_p] + [ct.c_int] * 4
    lib.controllable_count.restype = ct.c_int
    lib.target_layout.argtypes = [PTR, ct.POINTER(Layout)]
    lib.target_layout.restype = ct.c_int
    lib.agent_slot_info.argtypes = [PTR, ct.c_int, PTR, PTR, PTR, PTR]
    lib.agent_slot_info.restype = ct.c_int
    lib.reward_life_size.argtypes = []
    lib.reward_life_size.restype = ct.c_int
    lib.reward_params_size.argtypes = []
    lib.reward_params_size.restype = ct.c_int
    lib.reward_columns.argtypes = []
    lib.reward_columns.restype = ct.c_int
    lib.reward_column.argtypes = [ct.c_int]
    lib.reward_column.restype = ct.c_char_p
    lib.step_ddr_all.argtypes = [
        ct.POINTER(PTR), ct.c_int, ct.c_int,
        PTR, PTR, ct.c_int,
        PTR, ct.POINTER(TripStepAll), ct.c_int,
        PTR, PTR, PTR, PTR,
    ]
    lib.step_ddr_all.restype = None

    configure = ct.PyDLL(str(dest)).configure_ddr
    configure.argtypes = [ct.py_object, PTR]
    configure.restype = ct.c_int
    params = ct.create_string_buffer(lib.reward_params_size())
    mapping = read(DDR_PARAMS_PATH)
    if configure(mapping, ct.byref(params)) != 0:
        raise ValueError("DDR-v1 parameter loader rejected mapping")
    cols = tuple(lib.reward_column(i).decode() for i in range(lib.reward_columns()))
    lib.cv6_options.argtypes = [PTR, ct.c_int, ct.c_int]
    lib.cv6_options.restype = None
    lib.cv6_bases.argtypes = [PTR, ct.c_int, PTR, PTR]
    lib.cv6_bases.restype = None
    return lib, params, cols


class CV6Env(cv4.CV4Env):
    """Use C_v4's unchanged scene transitions, preferences and event-level labels."""

    def __init__(self, *args, route, **kwargs):
        if route not in ROUTES[1:]:
            raise ValueError(route)
        self.route = route
        with patch.object(cv4, "ROOT", ROOT), patch.object(cv4, "cv4_bridge", cv6_bridge):
            super().__init__(*args, **kwargs)
        self.ddr_params = ct.create_string_buffer(self.ddr_params.raw, self.lib.reward_params_size())
        self.lib.cv6_options(ct.byref(self.ddr_params), ROUTES.index(route), int(self.evaluation))
        assert self.max_steps == 90 and self.width == 1121
        self._taus = np.arange(self.max_steps,-1,-1,dtype=np.float32) / self.max_steps

    def open(self, i, map_id=None):
        # active_count_all also calls bridge_all on every newly seen scene.
        with patch.object(native, "bridge_all", lambda: self._bridge):
            super().open(i, map_id)

    def _new_preferences(self, i, slots, reset=False):
        super()._new_preferences(i,slots,reset)
        if not hasattr(self,"initial_speeds"):
            self.initial_speeds = np.zeros_like(self.init_distances)
            self.v_base = np.zeros_like(self.init_distances)
        if reset:
            self.lib.cv6_bases(self.ptrs[i], self.cap, self.initial_speeds[i].ctypes.data, self.v_base[i].ctypes.data)
        elif len(slots):
            # Native respawns have a fresh task, without changing any continuing vehicle.
            speeds = np.empty(self.cap,np.float32)
            bases = np.empty_like(speeds)
            self.lib.cv6_bases(self.ptrs[i], self.cap, speeds.ctypes.data, bases.ctypes.data)
            self.initial_speeds[i,slots] = speeds[slots]
            self.v_base[i,slots] = bases[slots]

    def slot_identity(self, i, slot):
        return dict(**super().slot_identity(i,slot), v0=float(self.initial_speeds[i,slot]),
                    v_base=float(self.v_base[i,slot]))

    def replay_conditions(self):
        task = np.empty((self.size,self.cap,5),np.float32)
        task[...,:3] = self.conditions
        task[...,3] = self._taus[self.ticks,None]
        task[...,4] = self.v_base/30.
        return task

    def actor_observations(self):
        return np.concatenate((self.obs_all,self.replay_conditions()),axis=-1)

    def _finish_step(self, env_enabled):
        pre = self.replay_conditions()
        ticks = self.ticks.copy()
        o = super()._finish_step(env_enabled)
        m = o["step_mask"]
        post = pre.copy()
        post[...,3] = self._taus[ticks+env_enabled,None]
        o["task_conditions"] = pre
        o["next_task_conditions"] = post
        o["time_limit"] = self.stats_all["time_limit"].astype(bool)
        get = lambda k: self.components[...,self.ix[k]]
        if (not np.array_equal(o["time_limit"], m & (post[...,3] <= .5/self.max_steps))
                or not np.array_equal(get("v_base")[m]/30.,pre[...,4][m])):
            raise RuntimeError("Native DDR-v4 task state disagrees with Actor input")
        k = o["kinematics"]
        for name in ("speed_mps","accel_mps2","v_free","p_max","raw_progress","progress","v_base","v0"):
            k[name] = get(name).copy()
        for key, field in (("v_curve","curve_speed_mps"),("v_lead","lead_speed_limit_mps"),
                           ("v_ref","reference_speed_mps")):
            k[key] = get(field).copy()
        if self.evaluation:
            o["rescore"] = {}
            o["rescore_terms"] = {}
            for name, suffix in zip(ROUTES, ("v3","global","deadline")):
                terms = o["reward_terms"].copy()
                valid = k["has_lane"] & (o["events"] == 0) & (get("progress_"+suffix) > 0) & (k["v_forward_mps"] > 2.5) & m
                terms["flow"] = .003*np.clip(k["lane_alignment"],0,1)*valid
                terms["drive"] = pre[...,0]*get("drive_"+suffix)
                terms["speed"] = get("speed_"+suffix).copy()
                o["rescore_terms"][name] = terms
                o["rescore"][name] = sum(terms.values())
            if not np.array_equal(o["rescore"][self.route],o["rewards_ddr"]):
                raise RuntimeError("Rescoring disagrees with actual route reward")
        return o

    def save(self):
        state = super().save()
        state["cv6"] = dict(route=self.route, max_steps=self.max_steps, initial_speeds=self.initial_speeds.copy(),
                            v_base=self.v_base.copy(), evaluation=self.evaluation)
        return state

    def restore(self, state):
        saved = state["cv6"]
        if (self.route,self.max_steps,self.evaluation) != (saved["route"],saved["max_steps"],saved["evaluation"]):
            raise ValueError("C_v6 clock, scoring or reward mismatch on resume")
        super().restore(state)
        self.initial_speeds[:] = saved["initial_speeds"]
        self.v_base[:] = saved["v_base"]
