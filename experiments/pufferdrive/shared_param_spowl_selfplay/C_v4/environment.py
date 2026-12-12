"""Native all-car first-life interaction, condition sampling and DDR-v3."""
from collections import Counter
from copy import deepcopy
import csv
import fcntl
from functools import lru_cache
import json
from pathlib import Path
import sys
from types import FunctionType
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
SP = ROOT.parent
for _path in (SP, SP / "bridge", SP / "C_v3_a_first_life"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import all_agents_env as native
from common_sp import VAL_MAP_IDS_PATH, atomic_write_json, read_json
from first_life import FirstLifeCollector
from trainer.pufferdrive import write_jsonl

LOW = np.array([.7,.5,.7], dtype=np.float32)
HIGH = np.array([1.3,1.5,1.3], dtype=np.float32)
TARGET = {"target_efficiency":[1.3,.7,.8], "target_default":[1.,1.,1.], "target_conservative":[.8,1.3,1.3]}
TERM_NAMES = ("drive", "flow", "goal", "risk", "comfort", "speed", "collision_event", "offroad_event")


def sub(text, old, new):
    if text.count(old) != 1:
        raise RuntimeError(f"Native DDR instrumentation anchor changed: {old}")
    return text.replace(old, new)


@lru_cache(maxsize=1)
def cv4_bridge():
    """Extend the native observation-only hook with quantities from the exact matched lane and executed motion."""
    path = ROOT / "build/native"
    path.mkdir(parents=True,exist_ok=True)
    with (path/"build.lock").open("a+") as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        source = native.DDR_HEADER_PATH.read_text()
        columns = "X(flow_alignment) X(forward_projection) X(displacement) X(nearest_lead_gap) X(scene_reset)"
        source = sub(source, "X(longitudinal_jerk) X(steering_change)",
                     "X(longitudinal_jerk) X(steering_change) " + columns)
        source = sub(source, "float *min_ttc, float *lead_limit)", "float *min_ttc, float *lead_limit, float *nearest_gap)")
        source = sub(source, "*min_ttc = INFINITY;", "*min_ttc = INFINITY;\n    *nearest_gap = INFINITY;")
        source = sub(source, "float front_speed = ", "*nearest_gap = fminf(*nearest_gap, gap);\n        float front_speed = ")
        source = sub(source, "ttc, lead;", "ttc, lead, gap;")
        source = sub(source, "vy, &ttc, &lead);", "vy, &ttc, &lead, &gap);")
        source = sub(source, "v[DDR_progress] = progress;", """v[DDR_progress] = progress;
    v[DDR_flow_alignment] = lane.lane >= 0 ? lane.alignment : 0;
    v[DDR_forward_projection] = vx * ego->heading_x + vy * ego->heading_y;
    v[DDR_displacement] = hypotf(ego->x-prev->x, ego->y-prev->y);
    v[DDR_nearest_lead_gap] = isfinite(gap) ? gap : -1;""")
        hook = (native.BRIDGE_DIR/"native_hooks_all.h").read_text()
        hook = sub(hook, "static void save_all_observations(Drive *env) {",
                   "static _Thread_local int cv4_scene_reset = 0;\nstatic void save_all_observations(Drive *env) {\n    cv4_scene_reset = 1;")
        c = (native.BRIDGE_DIR/"ddr_bridge_all.c").read_text()
        c = sub(c, "        c_step(env);", "        cv4_scene_reset = 0;\n        c_step(env);")
        c = sub(c, "            st->reward = env->rewards[s];",
                "            comp[(size_t)s * DDR_COUNT + DDR_scene_reset] = cv4_scene_reset;\n            st->reward = env->rewards[s];")
        files = {native.DDR_HEADER_PATH.name:source, "ddr_bridge_all.c":c, "native_hooks_all.h":hook,
                 "ddr_hook_all.h":(native.BRIDGE_DIR/"ddr_hook_all.h").read_text()}
        for name, text in files.items():
            dest=path/name
            if not dest.exists() or dest.read_text()!=text:
                dest.write_text(text)
        # Run the existing native bridge builder and ctypes loader in a private source namespace.
        build = native.bridge_all.__wrapped__
        env = dict(build.__globals__, BRIDGE_DIR=path, DDR_HEADER_PATH=path/native.DDR_HEADER_PATH.name)
        return FunctionType(build.__code__,env)()


@lru_cache(maxsize=2)
def training_pool(map_dir, validation_dir, num_maps):
    def scenario(directory, map_id):
        with (directory/f"map_{map_id:03d}.bin").open("rb") as f:
            name=f.read(16).rstrip(b"\x00").decode("ascii")
        if not name:
            raise ValueError(f"Missing WOMD scenario ID in map {map_id}")
        return name
    val_ids=read_json(VAL_MAP_IDS_PATH)
    validation={scenario(Path(validation_dir),int(i)) for i in val_ids}
    seen=set()
    selected=[]
    missing=overlaps=duplicates=0
    for i in range(num_maps):
        try:
            name=scenario(Path(map_dir),i)
        except FileNotFoundError:
            missing+=1
            continue
        if name in validation:
            overlaps+=1
        elif name in seen:
            duplicates+=1
        else:
            selected.append(i)
        seen.add(name)
    if len(validation)!=256 or not selected:
        raise ValueError("Incomplete fixed validation set or empty training map pool")
    return np.asarray(selected,np.int32),dict(training_numeric_ids=num_maps, unique_training_headers=len(seen),
              fixed_validation_scenarios=len(validation), excluded_validation_overlap=overlaps,
              excluded_duplicate_train_ids=duplicates, missing_paths=missing, candidate_maps=len(selected),
              identity="16-byte WOMD scenario_id in binary header; numeric IDs are split-local")


class CV4Env(native.AllAgentsDenseBatch):
    def __init__(self,map_dir,size,seed,threads,*,map_ids=None,load_ppo_background=False,ppo_network=None,
                 evaluation=False,condition_mode=None,validation_dir=None):
        if load_ppo_background or ppo_network is not None:
            raise ValueError("C_v4 uses the current shared Actor for all controlled vehicles")
        self.condition_mode=condition_mode or ("default" if evaluation else "train")
        modes={"all_random","default","train",*TARGET}
        if self.condition_mode not in modes or (not evaluation and self.condition_mode!="train"):
            raise ValueError(f"Unsupported condition protocol {self.condition_mode}")
        self.map_rng=np.random.default_rng(np.random.SeedSequence([seed,76219]))
        self.preference_rng=np.random.default_rng(np.random.SeedSequence([seed,76220]))
        self.invalid_maps=set()
        self.visits=Counter()
        self.density=Counter()
        self.map_cursor=self.map_passes=0
        self.map_order=np.empty(0,np.int32)
        self.pool=self.pool_info=None
        self._restoring=False
        if not evaluation:
            validation_dir=validation_dir or json.loads((SP.parent/"native_multiagent_tdmpc2/configs/resolved.json").read_text())["tdmpc2"]["drive_validation_dir"]
            self.pool,self.pool_info=training_pool(str(map_dir),str(validation_dir),int(native.NATIVE_CONFIG["env"]["num_maps"]))
            atomic_write_json(ROOT/"configs/training_scene_isolation.json",self.pool_info)
        self._bridge=cv4_bridge()
        with patch.object(native,"bridge_all",lambda:self._bridge):
            super().__init__(map_dir,size,seed,threads,map_ids=map_ids,evaluation=evaluation)
        # Scene changes below follow the actual native c_reset hook only.
        self.cfg["resample_frequency"]=-1
        self.conditions=np.ones((self.size,self.cap,3),np.float32)
        self.life_ordinal=np.zeros((self.size,self.cap),np.int32)
        self.previous_event=np.zeros((self.size,self.cap),np.uint8)
        for i in range(self.size):
            self._new_preferences(i,np.flatnonzero(self.active_mask[i]),reset=True)

    def _next_map(self):
        while True:
            if self.map_cursor==len(self.map_order):
                if len(self.invalid_maps)>=len(self.pool):
                    raise ValueError("No eligible training scenes")
                self.map_order=self.map_rng.permutation(self.pool)
                self.map_cursor=0
                self.map_passes+=1
            m=int(self.map_order[self.map_cursor])
            self.map_cursor+=1
            if m not in self.invalid_maps:
                return m

    def open(self,i,map_id=None):
        if map_id is not None:
            super().open(i,int(map_id))
        else:
            while True:
                m=self._next_map()
                try:
                    super().open(i,m)
                except ValueError as exc:
                    if str(exc)!=f"No valid controllable target on map {m}":
                        raise
                    self.invalid_maps.add(m)
                    # Base open closes an outgoing environment before probing; no stale handle survives.
                    continue
                break
        if not self._restoring:
            self.visits[int(self.maps[i])]+=1
            self.density[int(self.active_counts[i])]+=1

    def _new_preferences(self,i,slots,reset=False):
        if reset:
            self.life_ordinal[i]=0
            self.conditions[i]=1
            self.previous_event[i]=0
        for s in slots:
            self.previous_event[i,s]=0
            self.life_ordinal[i,s]+=1
            if self.condition_mode=="default":
                c=(1.,1.,1.)
            elif self.condition_mode=="train":
                c=(1.,1.,1.) if self.preference_rng.random()<.10 else self.preference_rng.uniform(LOW,HIGH)
            elif self.condition_mode in TARGET and s==int(self.targets[i]):
                c=TARGET[self.condition_mode]
            else:
                rng=np.random.default_rng(np.random.SeedSequence([self.seed,int(self.maps[i]),int(s),int(self.life_ordinal[i,s])]))
                c=rng.uniform(LOW,HIGH)
            self.conditions[i,s]=c

    def actor_observations(self):
        return np.concatenate((self.obs_all,self.conditions),axis=-1)

    def _finish_step(self,env_enabled):
        condition=self.conditions.copy()
        out=super()._finish_step(env_enabled)
        mask=out["step_mask"]
        events=out["events"]
        rows=self.components
        get=lambda k:rows[:,:,self.ix[k]]
        gap=get("nearest_lead_gap")
        align=get("flow_alignment")
        forward=get("forward_projection")
        valid=(get("lane_found")>0)&(events==0)&(get("progress")>0)&(forward>2.5)&mask
        flow=.003*np.clip(align,0,1)*valid
        starts=(events!=self.previous_event)&mask
        terms=dict(drive=condition[:,:,0]*get("drive_reward"),flow=flow,goal=get("goal_reward"),
                   risk=condition[:,:,2]*get("risk_reward"),comfort=condition[:,:,1]*get("comfort_reward"),
                   speed=get("speed_reward"),collision_event=get("collision_reward")*starts,
                   offroad_event=get("offroad_reward")*starts)
        terms={k:np.where(mask,v,np.float32(0)) for k,v in terms.items()}
        self.previous_event[mask]=events[mask]
        out["reward_terms"]=terms
        out["conditions"]=condition
        out["rewards_ddr_v1"]=out["rewards_ddr"]
        out["rewards_ddr_v2"]=out["rewards_ddr_v1"]-get("collision_reward")-get("offroad_reward")+terms["collision_event"]+terms["offroad_event"]
        out["rewards_ddr"]=sum(terms.values())
        out["kinematics"]=dict(distance_m=get("displacement").copy(),goal_distance_m=self.checks[:,:,1].copy(),
            lead_gap_m=np.where(gap>=0,gap,np.nan),lane_alignment=align.copy(),v_forward_mps=forward.copy(),
            has_lane=get("lane_found").astype(bool),ttc_s=get("ttc_capped_s").copy(),
            comfort_cost=get("comfort_cost").copy(),risk_cost=get("risk_cost").copy())
        native_reset=(get("scene_reset")>0)&mask
        if not np.array_equal(native_reset,out["truncated"]&mask):
            raise RuntimeError("Native scene reset and slot truncation disagree")
        for i in np.flatnonzero(env_enabled):
            boundary=native_reset[i,mask[i]]
            if boundary.any() and not boundary.all():
                raise RuntimeError(f"Partial scene reset signal on map {self.maps[i]}")
            if boundary.any():
                if not self.evaluation:
                    self.open(i)
                    self.map_switches+=1
                    out["replaced"][i]=True
                    self.replaced[i]=True
                self._new_preferences(i,np.flatnonzero(self.active_mask[i]),reset=True)
            else:
                self._new_preferences(i,np.flatnonzero(out["terminated"][i]&mask[i]))
        out["scene_reset"]=native_reset.any(axis=1)
        return out

    def sampling_summary(self):
        scenes=sum(self.density.values())
        return dict(unique_maps=len(self.visits),scene_starts=scenes,
                    mean_controlled_vehicles=sum(k*n for k,n in self.density.items())/scenes if scenes else None,
                    traffic_density_histogram={str(k):v for k,v in sorted(self.density.items())},
                    map_passes=self.map_passes,invalid_native_maps=len(self.invalid_maps))

    def save(self):
        state=super().save()
        state["cv4"]=dict(map_order=self.map_order.copy(),map_cursor=self.map_cursor,map_passes=self.map_passes,
            invalid_maps=sorted(self.invalid_maps),visits=dict(self.visits),density=dict(self.density),
            condition_mode=self.condition_mode,map_rng=deepcopy(self.map_rng.bit_generator.state),
            preference_rng=deepcopy(self.preference_rng.bit_generator.state),conditions=self.conditions.copy(),
            life_ordinal=self.life_ordinal.copy(),previous_event=self.previous_event.copy())
        return state

    def restore(self,state):
        self._restoring=True
        try:
            super().restore(state)
        finally:
            self._restoring=False
        s=state["cv4"]
        if s["condition_mode"]!=self.condition_mode:
            raise ValueError("Checkpoint condition protocol mismatch")
        self.map_order=s["map_order"].copy()
        self.map_cursor,self.map_passes=s["map_cursor"],s["map_passes"]
        self.visits,self.density=Counter(s["visits"]),Counter(s["density"])
        self.invalid_maps=set(s["invalid_maps"])
        self.map_rng.bit_generator.state=s["map_rng"]
        self.preference_rng.bit_generator.state=s["preference_rng"]
        for k in ("conditions","life_ordinal","previous_event"):
            getattr(self,k)[:]=s[k]


class _TrajectorySink:
    """Attach per-state metadata to the owned trajectory before CostReplay computes native frame costs."""
    def __init__(self, replay, condition, ticks, map_id):
        self.replay=replay
        self.condition=condition
        self.ticks=ticks
        self.map_id=int(map_id)

    @property
    def num_eps(self):
        return self.replay.num_eps

    def add(self,td):
        length=len(td["obs"])
        td["condition"]=torch.tensor(self.condition,dtype=torch.float32).expand(length,-1).clone()
        td["collection_world_step"]=torch.from_numpy(self.ticks.copy())
        td["map_id"]=torch.full((length,),self.map_id,dtype=torch.int64)
        if len(self.ticks)!=length or not np.all(np.diff(self.ticks)>0):
            raise RuntimeError("Trajectory collection timestamps do not match Replay rows")
        self.replay.add(td)


class CV4Collector(FirstLifeCollector):
    def __init__(self,env,*,collect_mode="all"):
        shape=(env.size,env.cap)
        self.pref=np.zeros((*shape,3),np.float32)
        self.tick_tape=np.zeros((*shape,env.max_steps+1),np.int64)
        self.tick=0
        self.ep_terms=np.zeros((*shape,len(TERM_NAMES)),np.float64)
        self.term_sums=np.zeros(len(TERM_NAMES),np.float64)
        self.v1_sums=np.zeros(shape,np.float64)
        self.v2_sums=np.zeros(shape,np.float64)
        self.closed_v1=self.closed_v2=0.
        super().__init__(env,collect_mode=collect_mode)
        # V4 calibrates at 100K from the actual recent Replay, not the old warmup.
        self.warmup_active=False

    def _begin_slot(self,env,i,s,*,bump_life=True):
        super()._begin_slot(env,i,s,bump_life=bump_life)
        self.pref[i,s]=env.conditions[i,s]
        self.tick_tape[i,s,0]=self.tick
        self.ep_terms[i,s]=0
        self.v1_sums[i,s]=self.v2_sums[i,s]=0

    def observe_and_commit(self,env,actions_all,step_out,replay,ep_log,world_steps):
        self.tick=int(world_steps)
        mask=step_out["step_mask"]
        if not np.array_equal(self.pref[mask],step_out["conditions"][mask]):
            raise RuntimeError("Preference changed in a collected lifecycle")
        i,s=np.nonzero(mask)
        self.tick_tape[i,s,self.length[i,s]+1]=world_steps
        for j,k in enumerate(TERM_NAMES):
            self.ep_terms[:,:,j]+=np.where(mask,step_out["reward_terms"][k],0)
        self.v1_sums+=np.where(mask,step_out["rewards_ddr_v1"],0)
        self.v2_sums+=np.where(mask,step_out["rewards_ddr_v2"],0)
        return super().observe_and_commit(env,actions_all,step_out,replay,ep_log,world_steps)

    def _commit_slot(self,i,s,replay,ep_log,world_steps,*,end_stats=None,replaced=False):
        length=int(self.length[i,s])
        if self.scene_life[i,s]!=1 or not length:
            return super()._commit_slot(i,s,replay,None,world_steps,end_stats=end_stats,replaced=replaced)
        sink=_TrajectorySink(replay,self.pref[i,s],self.tick_tape[i,s,:length+1],self.map_id[i,s])
        wrote=super()._commit_slot(i,s,sink,None,world_steps,end_stats=end_stats,replaced=replaced)
        if not wrote:
            raise RuntimeError("Valid first-life trajectory was not written")
        terms=self.ep_terms[i,s]
        if not np.isclose(terms.sum(),self.returns_ddr[i,s],atol=2e-5,rtol=1e-5):
            raise ValueError("Episode DDR-v3 sum disagrees with actual Replay endpoints")
        self.term_sums+=terms
        self.closed_v1+=self.v1_sums[i,s]
        self.closed_v2+=self.v2_sums[i,s]
        if ep_log is not None:
            write_jsonl(ep_log,dict(world_steps=int(world_steps),env_id=int(i),agent_slot=int(s),map_id=int(self.map_id[i,s]),
                       track_id=int(self.track_id[i,s]),life_id=int(self.life_id[i,s]),condition=self.pref[i,s].tolist(),
                       episode_length=length,replay_episode=sink.num_eps-1,terminated=bool(self.term[i,s,length]),
                       truncated=bool(self.trunc[i,s,length]),scene_replaced=bool(replaced),
                       success=bool(self.term[i,s,length]),collision_steps=int(self.collisions[i,s]),
                       offroad_steps=int(self.offroad[i,s]),episode_cost=int(self.collisions[i,s]+self.offroad[i,s]),
                       ddr_v1_return=float(self.v1_sums[i,s]),ddr_v2_return=float(self.v2_sums[i,s]),
                       ddr_v3_return=float(self.returns_ddr[i,s]),native_return=float(self.returns_native[i,s]),
                       ddr_v3_terms=dict(zip(TERM_NAMES,terms.tolist()))))
        return True

    def lifecycle_summary(self,updates=0):
        out=super().lifecycle_summary(updates)
        n=out["replay_transitions"]
        out.update(ddr_v3_term_sums=dict(zip(TERM_NAMES,self.term_sums.tolist())),
                   ddr_v3_term_means={k:float(v/n) if n else None for k,v in zip(TERM_NAMES,self.term_sums)},
                   ddr_v3_reward_sum=float(self.term_sums.sum()),ddr_v1_reward_sum=self.closed_v1,
                   ddr_v2_reward_sum=self.closed_v2)
        return out

    def save(self):
        state=super().save()
        state["cv4"]={k:deepcopy(getattr(self,k)) for k in (
            "pref","tick_tape","tick","ep_terms","term_sums","v1_sums","v2_sums","closed_v1","closed_v2")}
        return state

    def restore(self,state):
        super().restore(state)
        for k,v in state["cv4"].items():
            setattr(self,k,deepcopy(v))
