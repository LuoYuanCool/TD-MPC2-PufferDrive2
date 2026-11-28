"""Evaluate a fixed scene list in a separate CUDA process."""
import argparse
import csv

import numpy as np
import torch

from spowl_agent import (ROOT, BASE, VERSION, MODES, TELEMETRY, StructuredSPOWL, DenseBatch,
                         configuration, initialize, layout_for_loading, atomic_json, read)
from cost_budget import cost_to_go, windows
from offline_common import load
from structured_agent import make_agent
from trips import Trips
from validation import summarize


def weighted_percentile(values,weights,quantiles):
    ix = np.argsort(values)
    x,w = values[ix],weights[ix]
    return np.interp(quantiles,np.cumsum(w)/w.sum(),x).tolist()


def budget_statistics(events,limit):
    windows_by_episode = [windows(cost_to_go(np.isin(e,[1,2]))) for e in events if len(e)>=3]
    if not windows_by_episode:
        return dict(eligible_episodes=0, windows=0, mean=None, violation_rate=None)
    values = np.concatenate([w.flatten() for w in windows_by_episode])
    weights = np.concatenate([np.full(w.size,1/w.size) for w in windows_by_episode])
    return dict(eligible_episodes=len(windows_by_episode),windows=sum(map(len,windows_by_episode)),
                state_occurrences=len(values),mean=float(np.average(values,weights=weights)),
                violation_rate=float(np.average(values>limit,weights=weights)),
                quantiles_percent=[0,25,50,75,90,95,99,100],
                cost_to_go_quantiles=weighted_percentile(values,weights,np.array([0,.25,.5,.75,.9,.95,.99,1.])))


def squared_correlation(a,b):
    if not (len(a)>1 and a.std() and b.std()):
        return None
    return float(np.corrcoef(a,b)[0,1])


def prediction_statistics(event_sequences, predictions, value_predictions):
    actual = np.concatenate([np.isin(e,[1,2]) for e in event_sequences])
    gt = np.concatenate([cost_to_go(np.isin(e,[1,2]))[:-1] for e in event_sequences])
    x,v = np.concatenate(predictions),np.concatenate(value_predictions)
    finite = np.isfinite(x)&np.isfinite(v)
    skipped = int((~finite).sum())
    x,v,actual,gt = x[finite],v[finite],actual[finite],gt[finite]
    if not len(x):
        return dict(transitions=0,nonfinite=skipped)
    ix = np.argsort(-x,kind="stable")
    y = actual[ix]
    stops = np.r_[np.flatnonzero(np.diff(x[ix])!=0),len(x)-1]
    tp = np.cumsum(y)[stops]
    ap = ((np.diff(np.r_[0,tp])*tp/(stops+1)).sum()/tp[-1]) if tp[-1] else None
    return dict(transitions=len(x),nonfinite=skipped,actual_events=int(actual.sum()),
                immediate_cost_mae=float(np.abs(x-actual).mean()),
                immediate_cost_ap=float(ap) if ap is not None else None,
                immediate_predicted_collision_or_offroad_mean=float(x[actual].mean()) if actual.any() else None,
                immediate_predicted_normal_mean=float(x[~actual].mean()) if (~actual).any() else None,
                long_term_cost_prediction_mean=float(v.mean()),
                long_term_cost_mae=float(np.abs(v-gt).mean()),long_term_pearson=squared_correlation(v,gt))


def aggregate(rows):
    result = summarize(rows)
    for k in ("safe_success","dnf_rate","episode_cost","initial_discounted_cost","ddr_episode_return"):
        result[k] = float(np.mean([r[k] for r in rows]))
    return result


def numeric_diagnostics(env,lane,policy,plan):
    def values(data):
        return [float(v) if np.isfinite(v) else str(v) for v in data]
    return dict(**env.identity(lane),native_tick=int(env.ticks[lane]),
                observation=values(env.obs[lane]),policy_action=values(policy),plan_action=values(plan))


def numeric_row(env,trips,lane):
    length = int(trips.length[lane])
    if length:
        row = trips.result(env,lane,False,True)
        row.update(success=False,timeout_rate=False,terminated=False,truncated=True)
        return row
    identity = trips.origins[lane]
    distance = identity["start_goal_distance"]
    return dict(**identity,end_goal_distance=distance,starts_inside_goal_radius=distance<2.,
                episode_length=0,success=False,collision_rate=False,offroad_rate=False,timeout_rate=False,
                dnf_rate=True,episode_reward=0.,native_episode_return=0.,native_log_return=0.,
                route_completion=0.,average_speed=0.,collision_steps=0,offroad_steps=0,
                terminated=False,truncated=True,outer_map_replacement=False)


@torch.no_grad()
def evaluate(step,mode):
    cfg,settings=configuration()
    initialize()
    baseline = mode=="baseline"
    if baseline:
        saved = load(BASE/"checkpoints/final.pt")
        agent = make_agent(cfg,layout_for_loading(saved["native_layout"]),training=True)
    else:
        file = ROOT/"checkpoints"/("final.pt" if step==10_000_000 else f"step-{step:08d}.pt")
        saved = load(file)
        assert saved["version"]==VERSION and saved["configuration"]["spowl"]==settings
        agent = StructuredSPOWL(cfg,layout_for_loading(saved["native_layout"]),settings)
    assert saved["step"]==step and saved["updates"]==step
    agent.load(saved)
    maps = read(BASE/"configs/validation-map-ids.json")
    assert len(maps)==len(set(maps))==256
    rows,events,instant,value,plan_stats,failures = [],[],[],[],[],[]
    changed_actions = 0
    changed_distances = []
    for offset in range(0,256,cfg.drive_envs):
        group = maps[offset:offset+cfg.drive_envs]
        env = DenseBatch(cfg.drive_validation_dir,len(group),cfg.drive_eval_seed,cfg.drive_workers,
                         map_ids=group,evaluation=True)
        try:
            agent.plan_mean.zero_()
            trips=Trips(env)
            enabled = np.ones(env.size,dtype=bool)
            labels = [[] for _ in group]
            cost_prediction = [[] for _ in group]
            value_prediction = [[] for _ in group]
            ddr = np.zeros(env.size)

            def finish(i,term,trunc,failed):
                row=numeric_row(env,trips,i) if failed else trips.result(env,i,term,trunc)
                ev = np.asarray(labels[i],dtype=np.uint8)
                gt = cost_to_go(np.isin(ev,[1,2]))
                row.update(episode_cost=int(np.isin(ev,[1,2]).sum()),initial_discounted_cost=float(gt[0]),
                           ddr_episode_return=ddr[i],safe_success=bool(row["success"] and not
                                (row["collision_rate"] or row["offroad_rate"])),
                           numeric_failure=bool(failed))
                rows.append(row)
                events.append(ev)
                instant.append(cost_prediction[i])
                value.append(value_prediction[i])

            for tick in range(env.max_steps):
                torch.manual_seed(cfg.drive_eval_seed+offset*1000+tick)
                if baseline:
                    action = agent.act_batch(env.obs,trips.length==0,evaluation=True)
                    bad = ~np.isfinite(action).all(1)
                    diagnostics = (action,action)
                else:
                    action,mean,stats,bad,diagnostics = agent.step_actions(env.obs,trips.length==0,mode=mode,evaluation=True)
                    if mode=="full_spowl":
                        plan_stats.extend(stats[enabled].tolist())
                        planned = diagnostics[1].cpu().numpy()
                        rejected = enabled & ~bad & stats[:,TELEMETRY.index("plan_rejected")].astype(bool)
                        changed = rejected & ((planned!=action).any(1) | ~np.isfinite(planned).all(1))
                        changed_actions += int(changed.sum())
                        eligible = changed & np.isfinite(planned).all(1)
                        changed_distances.extend(np.linalg.norm(planned[eligible]-action[eligible],axis=1))
                    agent.plan_mean.copy_(mean)
                for i in np.flatnonzero(enabled & bad):
                    candidate = [v[i].detach().cpu().numpy() if isinstance(v,torch.Tensor) else v[i] for v in diagnostics]
                    failures.append(numeric_diagnostics(env,i,*candidate))
                    finish(i,False,True,True)
                enabled &= ~bad
                if not enabled.any():
                    break
                if not baseline:
                    z=agent.model.encode(torch.as_tensor(env.obs,device=agent.device),None)
                    a=torch.as_tensor(action,device=agent.device)
                    c=agent.cost_values(z,a,"cost_heads").squeeze(-1).cpu().numpy()
                    cv=agent.cost_values(z,a).squeeze(-1).cpu().numpy()
                _,reward,term,trunc=env.step(action,enabled)
                trips.observe(env,enabled)
                ddr += np.where(enabled,reward,0)
                for i in np.flatnonzero(enabled):
                    labels[i].append(int(env.stats["event"][i]))
                    if not baseline:
                        cost_prediction[i].append(float(c[i]))
                        value_prediction[i].append(float(cv[i]))
                for i in np.flatnonzero(enabled & (term|trunc)):
                    finish(i,term[i],trunc[i],False)
                enabled &= ~(term|trunc)
                if not enabled.any():
                    break
            if enabled.any():
                raise ValueError("Missing native termination in fixed validation")
        finally:
            env.close()
    assert len(rows)==256 and len({r["map_id"] for r in rows})==256
    order = {map_id:i for i,map_id in enumerate(maps)}
    indexed = sorted(zip(rows,events,instant,value),key=lambda p:order[p[0]["map_id"]])
    rows,events,instant,value = map(list,zip(*indexed))
    outside_ids = [i for i,r in enumerate(rows) if r["start_goal_distance"]>=2]
    assert len(outside_ids)==224
    limit = settings["cost_limit"]
    predictions = None if baseline else prediction_statistics(events,instant,value)
    plan = {}
    if plan_stats:
        data = np.asarray(plan_stats)
        for i,k in enumerate(TELEMETRY):
            good = data[np.isfinite(data[:,i]),i]
            plan[k] = float(good.mean()) if len(good) else None
        plan["choices"] = len(data)
        plan["bootstrap_changed_actions"] = changed_actions
        plan["bootstrap_changed_action_rate"] = changed_actions/len(data)
        plan["bootstrap_changed_action_mean_l2"] = float(np.mean(changed_distances)) if changed_distances else None
    path = ROOT/"evaluations"/mode/f"step-{step:08d}.json"
    path.parent.mkdir(parents=True,exist_ok=True)
    out = dict(step=step,mode=mode,evaluation_seed=cfg.drive_eval_seed,cost_limit=limit,
               metrics=aggregate(rows),outside=aggregate([rows[i] for i in outside_ids]),
               discounted_cost=budget_statistics(events,limit),
               outside_discounted_cost=budget_statistics([events[i] for i in outside_ids],limit),
               predictions=predictions,planning=plan,numeric_failures=failures,scenarios=rows)
    atomic_json(path,out)
    with path.with_suffix(".csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"{mode} {step:,}: {out['metrics']} | {out['discounted_cost']} | {plan}",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("step",type=int)
    p.add_argument("mode",choices=(*MODES,"baseline"))
    a=p.parse_args()
    evaluate(a.step,a.mode)
