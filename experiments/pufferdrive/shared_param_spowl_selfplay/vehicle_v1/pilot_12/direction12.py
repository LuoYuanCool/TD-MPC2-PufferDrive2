"""Frozen A, same pre-fork sequence panel and actions. No policy updates or evaluation labels."""
import csv
from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn.functional import cosine_similarity
from tensordict import TensorDict
from model11 import load_model, cv12_model
from C_v11.readout import OnlineReadout
from C_v11.imagination import masked_mean
from learner12 import Learner12

ROOT = Path(__file__).resolve().parent
SEED = 20261119


def panel():
    source = ROOT.parent / "pilot_01/D/checkpoints/resume-00200000.pt"
    data = torch.load(source, weights_only=False, mmap=True, map_location="cpu")["replay"]
    # Uniform without replacement over H=3 windows in the common parent, not fresh trajectories.
    starts = np.concatenate([np.arange(s,s+n-3) for s,n in data["spans"] if n >= 4])
    batches = np.random.default_rng(SEED).choice(starts, (32,256), replace=False)
    for b in batches:
        ix = torch.arange(4)[:,None] + torch.from_numpy(b)
        td = TensorDict({k:v[ix] for k,v in data["fields"].items()},batch_size=ix.shape)
        assert (td["episode"] == td["episode"][0]).all()
        yield td


def probe(step):
    arm = ROOT / 'runs/s1/A'
    ag, ck = load_model(arm / f'checkpoints/step-{step:08d}.pt')
    spec = ck["spec"]
    rd = OnlineReadout(ck["readout"],ag.device)
    replay = cv12_model.Replay(ag.cfg,spec["recent_replay_rows"],90,spec["mode"],device="cpu")
    learner = Learner12(ag, ck["calibration"], spec, rd)
    lam = ck['pid_readings']['lambda_eff']
    def grad(loss):
        return cv12_model.vec(loss, learner.pi_params)
    def cos(a,b):
        return float(cosine_similarity(a,b,dim=0))
    rows = []
    for batch, td in enumerate(panel()):
        obs,_,_,pk,_ = replay._prepare_batch(td)
        pk = pk.to(ag.device)
        ag.model.eval()
        with torch.no_grad():
            z = ag.model.encode(obs.to(ag.device), None)
        ag.model.train()
        ag.model.target_task_values.eval()
        ag.model.target_cost_values.eval()
        def loss(x):
            return -(masked_mean(ag.scale(x), valid, (1,2))*learner._rho_pi).mean()
        reward = {}
        for group in "ABCD":
            torch.manual_seed(SEED+batch)
            learner.arm = group
            (r, cost),_,(drive,goal,risk),local,_ = learner.objectives(z,pk,update_scale=False)
            valid = local[0]
            reward[group] = grad(r)
            if group == "A":
                gd, gt, gp = grad(loss(drive)), grad(loss(goal*pk[:1,:,6:7])), grad(cost)
                d0, p0, t0 = drive.detach(), risk.detach(), goal.detach()
            else:
                assert torch.equal(drive,d0) and torch.equal(risk,p0)
                if group == "D":
                    # Direction of model-predicted clean success, no time or distance weighting.
                    success = grad(loss(goal))
                else:
                    assert torch.equal(goal,t0)
        tail = 2*(reward["A"]-reward["C"])
        row = dict(batch=batch, step=step, lam=lam, drive_goal=cos(gd,gt),
                   tail_goal=cos(tail,gt), immediate_goal=cos(gd-tail,gt),
                   tail_over_goal=float(tail.norm()/gt.norm()))
        for group,g in reward.items():
            full = (g+lam*gp)/(1+lam)
            row[group+"_reward_cos"] = cos(g,success)
            row[group+"_total_cos"] = cos(full,success)
            row[group+"_total_norm"] = float(full.norm())
        assert np.isfinite(list(row.values())).all()
        rows.append(row)
    path = arm / f'eval/{step}/direction.csv'
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('x',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for key in list(rows[0])[2:]:
        x = np.array([r[key] for r in rows])
        print(step,key,"median",round(np.median(x),5),"negative",sum(x<0))


if __name__ == "__main__":
    probe(int(sys.argv[1]))
