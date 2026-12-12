"""Paired default-Actor replays on C_v4 distance, lead, turn, and near-goal failures."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent/"C_v4"
sys.path.insert(0,str(BASE.parent))
from common_sp import EVAL_SEED, VAL_MAP_IDS_PATH, ensure_cache_env, enforce_strict_fp32
ensure_cache_env()
from C_v4.model import BehaviorEncoder, create_agent, policy_actions
from cv5_env import CV5Env
from structured_agent import StructuredStateEncoder, layout_for_loading
from common_sp import load_spowl_cfg_and_safety
from common import layers


def actor_for_replay(saved, device):
    if device=="cuda":
        agent,cfg,_=create_agent(saved["native_layout"],compile_flag=False,seed=EVAL_SEED)
        agent.load(saved)
        agent.scale.load_state_dict(saved["scale"])
        agent.model.eval()
        return cfg, lambda obs:policy_actions(agent,obs,deterministic=True)
    cfg,_=load_spowl_cfg_and_safety(lr=3e-4,compile_flag=False,seed=EVAL_SEED)
    driver=layout_for_loading(saved["native_layout"])
    projection=layers.NormedLinear(256,512,act=layers.SimNorm(cfg))
    encoder=BehaviorEncoder(StructuredStateEncoder(driver,projection),saved["native_layout"]["obs_dim"])
    pi=layers.mlp(512+32,2*[cfg.mlp_dim],2*cfg.action_dim)
    for module,prefix in ((encoder,"_encoder.state."),(pi,"_pi.")):
        module.load_state_dict({k[len(prefix):]:v for k,v in saved["model"].items() if k.startswith(prefix)},strict=True)
        module.eval()
    def action(obs):
        mean,_=pi(encoder(torch.as_tensor(obs))).chunk(2,-1)
        return mean.tanh().numpy()
    return cfg,action


@torch.inference_mode()
def main(device):
    out=ROOT/"analysis/cv4"
    selected=json.loads((out/"selected_cases.json").read_text())
    maps=json.loads(VAL_MAP_IDS_PATH.read_text())
    frames=[]
    checks=[]
    offsets=sorted({maps.index(case["map_id"])//16*16 for case in selected})
    for step in (200000,3000000):
        enforce_strict_fp32(EVAL_SEED,label=f"C_v4 historical cases {step}")
        saved=torch.load(BASE/"checkpoints"/f"step-{step:08d}.pt",weights_only=False,map_location="cpu",mmap=True)
        cfg,act=actor_for_replay(saved,device)
        assert cfg.drive_envs==16
        del saved
        original=pd.read_csv(BASE/"evaluations"/str(step)/"default_actor_all_vehicles.csv",dtype={"scenario_id":str}).set_index(["scenario_id","track_id"])
        for offset in offsets:
            group=maps[offset:offset+16]
            env=CV5Env(cfg.drive_validation_dir,len(group),EVAL_SEED,cfg.drive_workers,map_ids=group,
                       load_ppo_background=False,evaluation=True,condition_mode="default")
            try:
                active=env.active_mask.astype(bool).copy()
                current=active.copy()
                wanted={}
                for case in selected:
                    if case["map_id"] in group:
                        lane=group.index(case["map_id"])
                        slots=np.flatnonzero(active[lane] & (env.track_ids[lane]==case["track_id"]))
                        assert len(slots)==1
                        slot=int(slots[0])
                        ident=env.slot_identity(lane,slot)
                        assert ident["scenario_id"]==case["scenario_id"]
                        wanted[(lane,slot)]=case
                for tick in range(env.max_steps):
                    lanes=current.any(axis=1)
                    if not any(current[i,s] for i,s in wanted):break
                    torch.manual_seed(EVAL_SEED+offset*1000+tick)
                    acted=active & lanes[:,None]
                    actions=np.zeros((*active.shape,2),np.float32)
                    actions[acted]=act(env.actor_observations()[acted])
                    res=env.step_all_agents(actions,lanes)
                    kin=res["kinematics"]
                    for (i,s),case in wanted.items():
                        if not current[i,s]:continue
                        component=lambda name:float(env.components[i,s,env.ix[name]])
                        frames.append(dict(**case,device=device,step=step,t=tick+1,remaining_s=(env.max_steps-tick-1)*env.cfg["dt"],
                            goal_distance_m=float(kin["goal_distance_m"][i,s]),speed_mps=float(env.stats_all["speed"][i,s]),
                            lead_gap_m=float(kin["lead_gap_m"][i,s]),curve_speed_mps=component("curve_speed_mps"),
                            lead_speed_limit_mps=component("lead_speed_limit_mps"),lane_found=bool(kin["has_lane"][i,s]),
                            lane_alignment=float(kin["lane_alignment"][i,s]),ttc_s=float(kin["ttc_s"][i,s]),
                            accel_action=float(actions[i,s,0]),steer_action=float(actions[i,s,1]),
                            progress=component("progress"),drive_reward=float(res["reward_terms"]["drive"][i,s]),
                            goal=bool(res["reached"][i,s]),event=int(res["events"][i,s])))
                    current &= ~(res["terminated"] | res["truncated"])
            finally:
                env.close()
        f=pd.DataFrame(frames)
        for (scene,track),g in f[f.step==step].groupby(["scenario_id","track_id"]):
            archived=original.loc[scene,track]
            delta=abs(float(g.goal_distance_m.iloc[-1])-float(archived.end_goal_distance))
            reached=bool(g.goal.iloc[-1])
            events=(int((g.event==1).sum()),int((g.event==2).sum()))
            aligned=delta<0.01 and reached==bool(archived.success) and len(g)==int(archived.episode_length) and events==(int(archived.collision_frames),int(archived.offroad_frames))
            checks.append(dict(scenario_id=scene,track_id=int(track),step=step,device=device,
                final_distance_absolute_diff=delta,absolute_distance_tolerance_m=.01,aligned=aligned,
                frames=len(g),archived_frames=int(archived.episode_length),success=reached,archived_success=bool(archived.success),
                collision_frames=events[0],offroad_frames=events[1],archived_collision_frames=int(archived.collision_frames),
                archived_offroad_frames=int(archived.offroad_frames),archived_distance_m=float(archived.end_goal_distance)))
        del act
        if device=="cuda":torch.cuda.empty_cache()
    f=pd.DataFrame(frames);assert f.groupby(["step","scenario_id","track_id"]).ngroups==2*len(selected)
    audit=pd.DataFrame(checks)
    target=out if device=="cuda" else out/"cpu"
    target.mkdir(exist_ok=True)
    audit.to_csv(target/"paired_case_validation.csv",index=False)
    ok=audit.groupby(["scenario_id","track_id"]).aligned.transform("all")
    audit["paired_aligned"]=ok
    f=f.merge(audit[["scenario_id","track_id","step","aligned","paired_aligned"]],on=["scenario_id","track_id","step"],validate="many_to_one")
    f.to_csv(target/"paired_case_frames.csv",index=False)
    print(f"Replayed {len(selected)} cases and {len(frames)} first-life frames. Both nodes matched archived results in {int(ok.sum())//2} cases. See paired_case_validation.csv for errors.")

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    main(parser.parse_args().device)
