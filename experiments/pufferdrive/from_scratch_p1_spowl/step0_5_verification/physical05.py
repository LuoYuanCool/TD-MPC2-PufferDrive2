"""Read-only physical generalization using the original CRN observer."""
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
import os
import random
from shutil import copy2

import numpy as np
import torch

from io05 import PROTOCOL, STEP0, dump, seed_one
from assets import PHYS, SEED, SPOWL, STAGE1, frozen_partner, master_agent, physical_model, read, saved_replay, stats
from check02 import DELTAS, FIELDS, errors, native_roll, physical_roll, ProbeBatch, capture, restore, rng_copy, history_np, to
from segmented import Segmented


def stage1_ids():
    return {r["scenario_id"] for r in read(STAGE1 / "data/train/manifest.json")["windows"]}


def cached_builds():
    import native_probe
    import native_reward_env
    import mixed_env
    import build_native
    folder = Path(os.environ["TMPDIR"])
    native_probe.OUT = folder / "observer"
    (native_probe.OUT / "build").mkdir(parents=True, exist_ok=True)
    observer = native_probe.OUT / "build/phys_probe.so"
    copy2(PHYS / "build/phys_probe.so", observer)
    observer.touch()
    # The existing bindings build on demand; point both builds outside history.
    original_ddr = native_reward_env.B
    original_native = mixed_env.ROOT
    ddr = folder / "ddr_readonly"
    native = folder / "native_readonly"
    for src, dst in ((original_ddr, ddr), (original_native, native)):
        if not dst.exists():
            dst.mkdir()
        (dst / "build").mkdir(exist_ok=True)
        for item in src.glob("*.c"):
            if not (dst / item.name).exists():
                (dst / item.name).symlink_to(item)
        for item in src.glob("*.h"):
            if not (dst / item.name).exists():
                (dst / item.name).symlink_to(item)
        for item in (src/"build").glob("*.so"):
            copy2(item, dst/"build"/item.name)
            (dst/"build"/item.name).touch()
    native_reward_env.B = ddr
    mixed_env.ROOT = native
    build_native.ROOT = native
    native_reward_env.NATIVE = native


def init_roll(obj, env, seed):
    size = env.size
    device = obj.phys.corners.device
    generator = torch.Generator(device=device).manual_seed(seed + 15)
    enabled = np.ones(size, bool)
    with torch.no_grad():
        for _ in range(4):
            old = env.obs.copy()
            x = to(old, device)
            eps = torch.randn((size, 2), generator=generator, device=device)
            previous = obj.policy(obj.Encoder_frozen_params(x), eps)[0].cpu().numpy()
            _, _, term, trunc = env.step(previous, enabled)
            assert not np.any(term | trunc), "Warm-up ended an anchor lifecycle"
        obs = env.obs.copy()
        _, tracks = env.measure(range(size))
        hist, has = history_np(old, obs, previous, enabled)
        batch = tuple(to(x,device) for x in (obs,hist,has,previous,enabled))
        eps = torch.randn((6,size,2),generator=generator,device=device)
        action = obj.rollout(*batch,5,eps=eps,record_risk=False).action[:5].detach()
    return batch, tracks, action, previous


def forecasts(obj, batch, actions, horizons):
    forecasts, gradients = {}, {}
    for kind in ("P0", "P1"):
        u = actions.detach().clone().requires_grad_(True)
        states, _, _, values = physical_roll(obj, *batch, u, kind == "P1")
        forecasts[kind] = states.detach().cpu().numpy()
        gradients[kind] = {}
        for h in horizons:
            rows = []
            for j in range(len(FIELDS)):
                (grad,) = torch.autograd.grad(values[h-1,:,j].sum(), u, retain_graph=True)
                rows.append(grad[:h].detach().cpu().numpy().transpose(1,0,2).reshape(len(u[0]), -1))
            gradients[kind][h] = np.stack(rows, axis=1)
    return forecasts, gradients


def direction_values(pred, native):
    complete = np.isfinite(native)
    pred,native = np.where(complete,pred,0.),np.where(complete,native,0.)
    norm = np.linalg.norm(pred,axis=1)*np.linalg.norm(native,axis=1)
    cos = np.divide((pred*native).sum(1), norm, out=np.full(len(pred),np.nan), where=norm>1e-16)
    selected = (np.abs(pred)>1e-8)&(np.abs(native)>1e-8)&complete
    good = ((pred*native>0)&selected).sum(1)
    counts = selected.sum(1)
    overlap = np.divide(good, counts, out=np.full(len(pred),np.nan), where=counts>0)
    return np.stack((cos,overlap), axis=1)


def one_sided(values, ids):
    keep = np.isfinite(values)
    ordered, inverse = np.unique(ids[keep],return_inverse=True)
    n = len(ordered)
    if not n:
        return None
    means = np.bincount(inverse, weights=values[keep]) / np.bincount(inverse)
    rng = np.random.default_rng(SEED)
    boots = np.concatenate([means[rng.integers(n,size=(200,n))].mean(1) for _ in range(100)])
    return float(np.quantile(boots,.05))


def summarize(ids, tracks, truth, truth_ids, pred, grad, fd, horizons):
    state_errors = {}
    directions = {}
    for h in horizons:
        a, b = [errors(pred[k][h-1],truth[h-1],tracks,truth_ids[h-1]) for k in ("P0","P1")]
        names = ("ego_goal_m","ego_speed_mps","partner_position_m","partner_speed_mps","partner_heading_rad")
        state_errors[h] = {}
        for j,name in enumerate(names):
            select = np.isfinite(a[:,j]) & np.isfinite(b[:,j])
            state_errors[h][name] = {k:stats(v[select],ids[select]) for k,v in
                (("P0",a[:,j]),("P1",b[:,j]),("P1_minus_P0",b[:,j]-a[:,j]))}
        for delta in DELTAS:
            result = {}
            directions[f"{h}/{delta}"] = result
            for j,name in enumerate(FIELDS):
                inputs = [direction_values(grad[k][h][:,j],fd[h,delta][:,j]) for k in ("P0","P1")]
                item = {k:dict(cosine=stats(r[:,0],ids),agreement=stats(r[:,1],ids),
                               agreement_lower_one_sided95=one_sided(r[:,1],ids))
                        for k,r in zip(("P0","P1"),inputs,strict=True)}
                change = inputs[1] - inputs[0]
                item["P1_minus_P0"] = dict(cosine=stats(change[:,0],ids),agreement=stats(change[:,1],ids))
                p = item["P1"]
                if min(p["cosine"]["N_scenes"],p["agreement"]["N_scenes"]) < PROTOCOL["direction_min_independent_scenes"]:
                    status = "INCONCLUSIVE"
                else:
                    status = "PASS" if (p["cosine"]["mean"] >= PROTOCOL["direction_mean_cosine_min"] and
                                          p["agreement_lower_one_sided95"] >= PROTOCOL["direction_agreement_one_sided95_min"]) else "FAIL"
                item["status"] = status
                result[name] = item
    gates = {}
    for h in horizons:
        forecasts_pass = [state_errors[h][key]["P1_minus_P0"]["ci95"][1] for key in ("partner_position_m","partner_speed_mps")]
        cells = [row["status"] for key,value in directions.items() if key.startswith(f"{h}/") for row in value.values()]
        gates[h] = ("INCONCLUSIVE" if any(v is None for v in forecasts_pass) or "INCONCLUSIVE" in cells
                    else "PASS" if max(forecasts_pass) < 0 and all(k=="PASS" for k in cells) else "FAIL")
    return dict(N_scenes=len(ids), forecast_errors=state_errors, directions=directions, gates=gates, case_ids=ids.tolist())


def old_subset():
    cached_builds()
    saved = saved_replay()
    agent = master_agent(saved, 5)
    obj = Segmented(agent, frozen_partner(agent.device), physical_model(agent.device))
    maps = [r for r in read(PHYS/"stage7_critic_calibration/configs/cal_split.json")["cal_train"] if r["distance"]>20][:48]
    ids = np.array([r["scenario_id"] for r in maps])
    env = ProbeBatch(agent.cfg.drive_map_dir,len(maps),SEED,agent.cfg.drive_workers,
                     map_ids=[r["map_id"] for r in maps],evaluation=True)
    try:
        batch, tracks, actions, previous = init_roll(obj, env, SEED)
        assert np.array_equal(ids, [env.identity(i)["scenario_id"] for i in range(env.size)])
        with np.load(STEP0/"check02_native_raw.npz") as cached:
            assert np.array_equal(ids,cached["scenario_id"])
            assert all(np.array_equal(x.detach().cpu().numpy(),cached[k])
                       for x,k in zip(batch[:3],("obs0","history","has"),strict=True))
            assert np.array_equal(actions.cpu().numpy(),cached["actions"])
            exclude = np.isin(ids,list(stage1_ids()))
            assert exclude.sum() == 3
            take = ~exclude
            pred, grad = forecasts(obj,tuple(x[take] for x in batch),actions[:,take],(1,3,5))
            for kind in ("P0","P1"):
                assert np.allclose(pred[kind],cached[kind+"_prediction"][:,take],rtol=0,atol=1e-6)
            ret = summarize(ids[take],tracks[take],cached["truth"][:,take],cached["truth_ids"][:,take],pred,grad,
                            {(h,d):cached[f"fd{h}_{d}"][take] for h in (1,3,5) for d in DELTAS},(1,3,5))
            ret["excluded_train_scenarios"] = ids[exclude].tolist()
            ret["original_cached_CRN_used"] = True
            dump("physical_h5_pure.json",ret)
            print("45 unseen scenes",ret["gates"],flush=True)
    finally:
        env.close()


def h3_manifest():
    from io05 import HERE
    path = HERE/"h3_manifest.json"
    if path.exists():
        return read(path)["scenes"]
    pool = read(PHYS/"stage6_hybrid_phys_mppi/configs/cohorts.json")["history"]
    stage4 = read(PHYS/"stage4_terminal_bootstrap/data/holdout/plan.json")["anchors"]
    prior_type = {r["scenario_id"]:r["stratum"] for r in stage4}
    train = stage1_ids()
    metadata = {}
    for fname in sorted((SPOWL/"gradient_diagnostics/raw").glob("validation-*.npz")):
        with np.load(fname) as f:
            for i, token in enumerate(f["scenario_id"]):
                scene = str(token)
                motion = f["obs"][i,0,8:225].reshape(31,7)
                occupied = motion[:,3]>1e-6
                n = int(occupied.sum())
                near = int((occupied & (np.linalg.norm(motion[:,:2],axis=1)<15/50)).sum())
                event = f["event"][i,:f["length"][i]]
                bad = event[np.isin(event,[1,2])]
                ty = "pre_collision" if len(bad) and bad[0] == 1 else "pre_offroad" if len(bad) else "normal"
                metadata[scene] = (prior_type.get(scene,ty),n,near)
    strata = defaultdict(list)
    assert len(pool)==len({r["scenario_id"] for r in pool})==256
    for row in pool:
        scene = row["scenario_id"]
        if scene in train or row["start_goal_distance"] <= 10.:
            continue
        ty, count, near = metadata[scene]
        key = (ty, "0" if not count else "1-4" if count<=4 else "5+", "0" if not near else "1" if near==1 else "2+")
        strata[key].append(dict(**row, stratum=list(key), valid_partners=count, partners_within_15m=near))
    source_n = sum(map(len,strata.values()))
    n = PROTOCOL["h3_scene_count"]
    assert source_n>=n
    rng = np.random.default_rng(PROTOCOL["h3_scene_seed"])
    group = sorted(strata)
    remainder = np.array([n*len(strata[k])/source_n for k in group])
    quotas = np.floor(remainder).astype(int)
    order = np.argsort(-(remainder-quotas),kind="stable")
    quotas[order[:n-quotas.sum()]] += 1
    result = []
    for k,q in zip(group,quotas,strict=True):
        result.extend(strata[k][j] for j in rng.choice(len(strata[k]),q,replace=False))
    result = [result[i] for i in rng.permutation(n)]
    assert len({r["map_id"] for r in result}) == len({r["scenario_id"] for r in result}) == n
    dump("h3_manifest.json",dict(scenes=result, eligible=source_n, minimum_start_distance_m=10,
         seed=PROTOCOL["h3_scene_seed"], overlap_stage1=0, use="development",
         stratum_rule="Historical Stage 4 scene class where available; otherwise first incident class in the archived trace. Stratified by valid-partner count and count within 15 m at reset.",
         stratum_counts=[dict(stratum=list(k),available=len(strata[k]),selected=int(q))
                         for k,q in zip(group,quotas,strict=True)]),immutable=True)
    return result


def new_h3():
    maps = h3_manifest()
    agent = seed_one(5)
    obj = Segmented(agent, frozen_partner(agent.device), physical_model(agent.device))
    # The CRN protocol matches Check 0.2. The fresh Seed-1 model supplies the
    # stochastic unsquashed policy, and all comparisons use its same sampled actions.
    env = ProbeBatch(agent.cfg.drive_validation_dir,len(maps),SEED,agent.cfg.drive_workers,
                     map_ids=[r["map_id"] for r in maps],evaluation=True)
    try:
        ids = np.array([r["scenario_id"] for r in maps])
        assert np.array_equal(ids,[env.identity(i)["scenario_id"] for i in range(env.size)])
        batch, tracks, actions, previous = init_roll(obj,env,SEED)
        base = actions[:3].cpu().numpy()
        pred, grad = forecasts(obj,batch,actions[:3],(3,))
        snap = ({i:capture(env,i) for i in range(env.size)},rng_copy(),deepcopy(env.rng.bit_generator.state))
        rng = (random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state())
        result = native_roll(env,snap,rng,base,previous,obj.phys)
        compare = native_roll(env,snap,rng,base,previous,obj.phys)
        assert all(np.array_equal(a,b) for a,b in zip(result,compare,strict=True))
        truth,truth_ids,values,events,terms = result
        raw = {}
        for delta in DELTAS:
            diffs = np.zeros((len(ids),len(FIELDS),6),np.float64)
            for t in range(3):
                for d in range(2):
                    a,b = base.copy(),base.copy()
                    a[t,:,d] = np.clip(a[t,:,d]+delta,-1,1)
                    b[t,:,d] = np.clip(b[t,:,d]-delta,-1,1)
                    high = native_roll(env,snap,rng,a,previous,obj.phys)[2][-1]
                    low = native_roll(env,snap,rng,b,previous,obj.phys)[2][-1]
                    diffs[:,:,2*t+d] = (high-low)/(2*delta)
                    diffs[np.abs(base[t,:,d])+delta>1,:,2*t+d] = np.nan
            raw[3,delta] = diffs
            print("96 validation scenes: completed CRN branches for delta",delta,flush=True)
        ret = summarize(ids,tracks,truth,truth_ids,pred,grad,raw,(3,))
        ret.update(baseline_exact=True, action_saturated_fraction=float((np.abs(base)>.95).mean()),
                   native_goals=int(terms.sum()), accident_scenes=int(events[-1].sum()))
        dump("physical_h3_dev.json",ret)
        print("96 dev scenes",ret["gates"],flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    import sys
    sys.argv[1:] = sys.argv[1:] or ["both"]
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    if sys.argv[1] in ("both","h5"):
        old_subset()
    if sys.argv[1] in ("both","h3"):
        if sys.argv[1] == "h3": cached_builds()
        new_h3()
