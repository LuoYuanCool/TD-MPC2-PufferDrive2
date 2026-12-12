"""Read-only policy probe on the same first-frame observation for every validation vehicle."""
import csv
import fcntl
from pathlib import Path

import numpy as np
import torch

from common_sp import (EVAL_SEED, RESUME_10M, VAL_MAP_IDS_PATH, atomic_torch_save, atomic_write_json,
                       create_warmstart_spowl_agent, load_spowl_cfg_and_safety, read_json)
from diagnostics_and_report import analytic_squashed_gaussian_kl, policy_params_on_obs
from all_agents_env import AllAgentsDenseBatch
from spowl_agent import layout_for_loading

ROOT = Path(__file__).resolve().parent


def fixed_reference():
    path = ROOT / "checks/validation_first_observations.pt"
    path.parent.mkdir(exist_ok=True)
    with (path.parent / "actor_probe.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.is_file():
            return torch.load(path, map_location="cpu", weights_only=True)
        maps = read_json(VAL_MAP_IDS_PATH)
        if len(set(maps)) != len(maps) or len(maps) != 256:
            raise ValueError("Invalid fixed validation map manifest")
        cfg, _ = load_spowl_cfg_and_safety(compile_flag=False, seed=EVAL_SEED)
        obs, keys = [], []
        for start in range(0,len(maps),cfg.drive_envs):
            group = maps[start:start+cfg.drive_envs]
            env = AllAgentsDenseBatch(cfg.drive_validation_dir,len(group),EVAL_SEED,cfg.drive_workers,
                                      map_ids=group,load_ppo_background=False,evaluation=True)
            try:
                for i,map_id in enumerate(group):
                    for s in np.flatnonzero(env.active_mask[i]):
                        x = env.obs_all[i,s].copy()
                        if x[6] != 0 or not np.isfinite(x).all():
                            raise RuntimeError("Probe observation outside valid first-life reset observations")
                        obs.append(x)
                        keys.append((int(map_id),int(env.track_ids[i,s]),int(s),int(s == env.targets[i])))
            finally:
                env.close()
        if len(keys) != 1802 or len({(m,t) for m,t,_,_ in keys}) != len(keys):
            raise ValueError("Duplicate or incomplete validation vehicle IDs")
        obs = torch.from_numpy(np.stack(obs))
        saved = torch.load(RESUME_10M,map_location="cpu",mmap=True, weights_only=False)
        layout = layout_for_loading(saved["native_layout"])
        del saved
        baseline, _, _, _ = create_warmstart_spowl_agent(layout,checkpoint_path=RESUME_10M,compile_flag=False,
                                                         seed=EVAL_SEED,reset_actor_update_count=False)
        baseline.model.eval()
        mu, ls, a = policy_params_on_obs(baseline, obs)
        # Repeat an actual forward for the A10M self-control.
        mu0,ls0,a0 = policy_params_on_obs(baseline,obs)
        action_l2 = torch.linalg.vector_norm(a0-a,dim=-1)
        kl = analytic_squashed_gaussian_kl(mu0,ls0,mu,ls)
        if action_l2.max() != 0 or kl.abs().max() > 1e-12:
            raise RuntimeError("A10M repeat action or self-KL drift on identical observations")
        atomic_write_json(path.parent / "actor_drift_A10M.json",dict(
            n_scenes=len(maps),n_vehicles=len(keys),action_l2_vs_A10M=float(action_l2.mean()),
            policy_kl_vs_A10M=float(kl.mean()),actor_std_mean=float(ls0.exp().mean()),
            max_repeated_forward_l2=float(action_l2.max()),max_self_kl=float(kl.abs().max()),evaluation_seed=EVAL_SEED))
        data=dict(obs=obs,keys=torch.tensor(keys),mean=mu,log_std=ls,action=a)
        atomic_torch_save(data,path)
        return data


@torch.no_grad()
def probe(agent, out_dir):
    """Run after closed-loop eval in its separate process; weights and training state stay untouched."""
    ref=fixed_reference()
    mu,ls,a = policy_params_on_obs(agent,ref["obs"])
    delta = torch.linalg.vector_norm(a-ref["action"],dim=-1)
    kl = analytic_squashed_gaussian_kl(mu,ls,ref["mean"],ref["log_std"])
    std=ls.exp()
    if not all(torch.isfinite(x).all() for x in (delta,kl,std)) or kl.min() < -1e-10:
        raise FloatingPointError("Non-finite policy drift or negative analytic KL")
    out_dir=Path(out_dir)
    data = dict(n_scenes=256,n_vehicles=len(delta),evaluation_seed=EVAL_SEED,
                observation_set="First real reset observation of each controlled validation vehicle; vehicle-weighted",
                action_definition="L2 distance between tanh of pre-squash means in normalized two-dimensional action space",
                kl_direction="KL(current || A10M), exact pre-squash diagonal Gaussians; shared tanh preserves KL",
                std_definition="Pre-squash standard deviation, averaged over both dimensions and all vehicles",
                action_l2_vs_A10M=float(delta.mean()),policy_kl_vs_A10M=float(kl.mean()),actor_std_mean=float(std.mean()),
                std_per_action=std.mean(0).tolist(),reference_std_mean=float(ref["log_std"].exp().mean()))
    per=out_dir/"actor_drift_per_vehicle.csv"
    tmp=per.with_suffix(".tmp")
    with tmp.open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["map_id","track_id","slot","is_target","action_l2","kl_current_vs_A10M","std_long","std_steer"])
        for key,l2,k,s in zip(ref["keys"].tolist(),delta.tolist(),kl.tolist(),std.tolist()):
            w.writerow([*key,l2,k,*s])
    tmp.replace(per)
    atomic_write_json(out_dir/"actor_drift.json",data)
    return data
