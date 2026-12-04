"""Forward predictions, within-trip open-loop windows and observed-score calibration."""
import json

from diagnostic_io import (ROOT, RAW, PPO, IDS, GROUP, array, atomic_json, clean, flags,
                           make_agent, np, read_group, scene_table, torch)
from common import math as tm
from event_windows import windows
from world_replay import corr

@torch.no_grad()
def main():
    agent = make_agent()
    model, gamma = agent.model, agent.discount
    meta = json.loads((ROOT / "replay.json").read_text())
    hist = json.loads((ROOT / "verification.json").read_text())
    ppo_rows = scene_table(PPO/"per_scene_10m.csv")
    groups = {k:[] for k in ("collision","offroad","normal")}
    row_blocks = []
    global_start = 0
    for offset in range(0,len(IDS),GROUP):
        block = read_group(offset)
        for lane, mid in enumerate(block["map_id"]):
            n = int(block["length"][lane])
            obs = torch.as_tensor(block["obs"][lane,:n+1], device=agent.device)
            a = torch.as_tensor(block["mppi"][lane,:n], device=agent.device)
            z = model.encode(obs,None)
            znext = model.next(z[:-1],a,None)
            phat = array(model.termination(znext,None)).ravel()
            pred = array(tm.two_hot_inv(model.reward(z[:-1],a,None), agent.cfg)).ravel()
            reward = block["r_ddr"][lane,:n]
            goal = block["goal"][lane,:n]
            term = block["terminated"][lane,:n]
            col, off = (block[k][lane,:n] for k in ("collision","offroad"))
            assert np.array_equal(goal,term)
            event = col.astype(np.int8) + 2*off.astype(np.int8)
            critical, full = windows(event,goal)
            true_return = np.empty(n, dtype=np.float64)
            tail = 0.
            for t in reversed(range(n)):
                tail = float(reward[t]) + gamma*tail
                true_return[t] = tail
            observed_subset = clean(ppo_rows[int(mid)]) and bool((col | off).any())
            plan = block["plan_values"][lane,:n].astype(np.float64)
            assert np.all((plan[:,1]==0)|(plan[:,1]==1))
            np.testing.assert_allclose(plan[:,0]+plan[:,3], plan[:,4],atol=2e-5,rtol=2e-6)
            for tag, starts in full.items():
                if not len(starts):continue
                idx = torch.as_tensor(starts,device=agent.device)
                zp = z[idx]
                data = []
                for h in range(3):
                    act = a[idx+h]
                    rp = tm.two_hot_inv(model.reward(zp,act,None),agent.cfg).squeeze(-1)
                    zp = model.next(zp,act,None)
                    zreal = z[idx+h+1]
                    cosine = torch.nn.functional.cosine_similarity(zp,zreal,dim=-1)
                    mse = (zp-zreal).square().mean(-1)
                    mae = (rp-torch.as_tensor(reward[starts+h],device=agent.device)).abs()
                    data.append(array(torch.stack((cosine,mse,mae),-1)))
                groups[tag].append(np.stack(data,axis=1))
            row_blocks.append(dict(map_id=np.full(n,mid),tick=np.arange(n), collision=col, offroad=off,
                goal=goal, terminated=term, reward=reward, predicted_reward=pred, p_goal=phat,
                true_return=true_return, critical_collision=critical["collision"]>0, critical_offroad=critical["offroad"]>0,
                subset=np.full(n,observed_subset), historical_subset=np.full(n,int(mid) in hist["ppo_clean_td_incident_archived"]),
                reward_sum=plan[:,0], gate=plan[:,1], terminal_q=plan[:,2], boot=plan[:,3], J=plan[:,4]))
            global_start += n
    v = {k:np.concatenate([b[k] for b in row_blocks]) for k in row_blocks[0]}
    assert global_start == meta["steps"]
    np.savez_compressed(RAW / "step_predictions.npz", **v)
    result = {}
    called = v["p_goal"]>.5
    goal = v["terminated"]
    precision = float(goal[called].mean()) if called.any() else None
    result["heads"] = dict(precision=precision, called=int(called.sum()),
          true_positive=int((goal&called).sum()), actual_goals=int(goal.sum()),
          true_positive_on_accident=int((goal&(v["collision"]|v["offroad"])).sum()),
          threshold=.5, termination_input="model.next(model.encode(o_t), executed_a_t)", groups={})
    for tag, mask in dict(collision=v["collision"],offroad=v["offroad"],goal=goal,
                          normal=~(goal|v["collision"]|v["offroad"])).items():
        non_goal = mask&~goal
        result["heads"]["groups"][tag]=dict(n=int(mask.sum()), true_ddr=float(v["reward"][mask].mean(dtype=np.float64)),
            predicted_ddr=float(v["predicted_reward"][mask].mean(dtype=np.float64)),
            mae=float(np.abs(v["reward"][mask]-v["predicted_reward"][mask]).mean(dtype=np.float64)),
            mean_probability=float(v["p_goal"][mask].mean(dtype=np.float64)),
            calls=int((mask&called).sum()), non_goal_n=int(non_goal.sum()), false_calls=int((non_goal&called).sum()),
            recall=float(called[mask].mean()) if tag=="goal" else None,
            fpr=float(called[non_goal].mean()) if non_goal.any() else None)
    result["world"] = {}
    for tag, arrays in groups.items():
        scores=np.concatenate(arrays,axis=0)
        assert np.isfinite(scores).all()
        result["world"][tag]=dict(windows=len(scores),horizons=[
            dict(h=i+1,cosine=float(vals[0]),mse=float(vals[1]),reward_mae=float(vals[2]))
            for i,vals in enumerate(scores.mean(axis=0,dtype=np.float64))])
    result["planner"]={}
    for tag, mask in dict(all=np.ones(len(goal),bool),pre_collision=v["critical_collision"],
                          pre_offroad=v["critical_offroad"],ppo_clean_td_incident=v["subset"],
                          archived_ppo_clean_td_incident=v["historical_subset"]).items():
        j, gt = v["J"][mask], v["true_return"][mask]
        result["planner"][tag]=dict(steps=int(mask.sum()),scenes=len(np.unique(v["map_id"][mask])),
            gated_reward_mean=float(v["reward_sum"][mask].mean()), gate_mean=float(v["gate"][mask].mean()),
            hard_cutoff_rate=float((v["gate"][mask]==0).mean()), gated_terminal_value_mean=float(v["boot"][mask].mean()),
            ungated_terminal_q_mean=float(v["terminal_q"][mask].mean()), J_mean=float(j.mean()),true_return_mean=float(gt.mean()),
            mean_bias=float((j-gt).mean()),mae=float(np.abs(j-gt).mean()),pearson=corr(j,gt))
    result["subset_details"] = dict(replayed_map_ids=np.unique(v["map_id"][v["subset"]]).tolist(),
        archived_map_ids=hist["ppo_clean_td_incident_archived"],
        actual_outside_scenes=len({int(m) for m in v["map_id"][v["subset"]] if float(ppo_rows[m]["start_goal_distance"])>=2}))
    atomic_json(ROOT / "forward.json",result)
    print("Forward results", json.dumps({k: result[k] for k in ("heads","world","planner")},allow_nan=False),flush=True)

if __name__ == "__main__":
    main()
