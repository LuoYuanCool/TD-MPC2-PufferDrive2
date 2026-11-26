"""Frozen two-checkpoint probes using the same pre-action observations, controls and head pairs."""
import argparse
import csv
import re
from collections import defaultdict

from settings import *
from common import math as tdmath
from common.parser import cfg_to_dataclass
from omegaconf import OmegaConf
from tdmpc2 import TDMPC2

DEST = ROOT / "probes"
INPUTS = DEST / "fixed-teacher-states.pt"
FORKS = NATIVE / "diagnostics/low_speed_1m/raw"
PROBE_SEED = 718817
EPS = 1e-6

def mapping():
    header=(PUFFER / "pufferlib/ocean/drive/drive.h").read_text()
    m=re.search(r"ACCELERATION_VALUES\[7\]\s*=\s*\{([^}]+)\}",header)
    vals=[float(s.strip().rstrip("f")) for s in m.group(1).split(",")]
    if vals[0]!=-4. or vals[-1]!=4. or "acceleration *= ACCELERATION_VALUES[6]" not in header:
        raise ValueError("Unexpected native Classic acceleration mapping")
    return dict(action=-1.,acceleration_mps2=-vals[6],interpretation="maximum negative longitudinal acceleration; brakes a forward-moving vehicle, accelerates a reversing vehicle backwards")

def tensor_packet(rows):
    return dict(obs=torch.as_tensor(np.stack([r["obs"] for r in rows])),
                action=torch.as_tensor(np.stack([r["action"] for r in rows])),
                records=[{k:v for k,v in r.items() if k not in ("obs","action")} for r in rows])

@torch.no_grad()
def prepare_inputs():
    if INPUTS.is_file(): return torch.load(INPUTS,map_location="cpu",weights_only=False,mmap=True)
    full_ids=set(); outside=set(); positive=[]; eligible=[]; network=None
    for offset in range(0,len(IDS),16):
        ids=IDS[offset:offset+16]
        env=MixedBatch(BASE["drive_validation_dir"],len(ids),BASE["drive_eval_seed"],BASE["drive_workers"],
                       evaluation=True,map_ids=ids,network=network)
        network=env.network
        try:
            starts=[env.identity(i) for i in range(env.size)]
            use=np.array([v.initial_distance>=2 for v in env.layouts])
            outside.update(m for m,valid in zip(ids,use) if valid);full_ids.update(ids)
            active=np.ones(env.size,bool)
            for t in range(env.max_steps):
                before=env.obs.copy()
                # Use the archived teacher evaluation batch shape throughout. Only active lives are stepped.
                a=teacher_actions(env,np.ones(env.size,bool))
                _,r,te,tr=env.step(a,active)
                for i in np.flatnonzero(active & use):
                    action=env.envs[i].actions[env.targets[i]].copy()
                    if not np.array_equal(action,a[i]):raise ValueError("Applied teacher control differs")
                    row=dict(map_id=int(ids[i]),scenario_id=starts[i]["scenario_id"],t=t,obs=before[i],action=action,
                             reward=float(r[i]),terminated=bool(te[i]),truncated=bool(tr[i]),
                             speed_before_signed=float(before[i,2]*100),start_distance=float(env.layouts[i].initial_distance),
                             distance_before=float(np.linalg.norm(before[i,:2])*200),distance_after=float(env.stats["distance"][i]))
                    if te[i] and r[i]==1.: positive.append(row)
                    if not (te[i] or tr[i]):eligible.append(row)
                active &= ~(te|tr)
                if not active.any():break
            if active.any():raise ValueError("Incomplete teacher evaluation")
        finally:env.close()
    if len(full_ids)!=256 or len(outside)!=224 or len(eligible)<500 or not positive:
        raise ValueError("Unexpected teacher probe population")
    rng=np.random.default_rng(PROBE_SEED)
    selected=[eligible[i] for i in rng.choice(len(eligible),500,replace=False)]
    head_pairs=np.stack([rng.choice(BASE["num_q"],2,replace=False) for _ in selected])
    pack=dict(goal=tensor_packet(positive),critic=tensor_packet(selected),critic_heads=torch.from_numpy(head_pairs),
              unique_eligible_maps=len({r["map_id"] for r in eligible}),nonterminal_population=len(eligible),
              outside_scenes=len(outside),eval_seed=BASE["drive_eval_seed"],state_sample_seed=PROBE_SEED)
    tmp=INPUTS.with_suffix(".tmp");torch.save(pack,tmp);tmp.replace(INPUTS);INPUTS.chmod(0o444)
    return pack

def read_forks():
    statefile=FORKS/"fork-states.pt"; csvfile=FORKS/"real-branches.csv"
    if not statefile.exists() or not csvfile.exists():
        return None,"Missing archived observations or physical branch outcomes"
    snaps=torch.load(statefile,map_location="cpu",weights_only=False,mmap=True)
    if any("obs" not in s for s in snaps):return None,"No archived pre-action observation"
    by={(int(s["map_id"]),int(s["t"])):s["obs"] for s in snaps}
    with csvfile.open() as f:rows=[r for r in csv.DictReader(f) if r["forced_steps"]=="1"]
    obs=np.stack([by[(int(r["map_id"]),int(r["t"]))] for r in rows])
    return (rows,torch.from_numpy(obs),torch.tensor([[float(r["longitudinal"]),float(r["steering"])] for r in rows]),
            torch.tensor([[int(r["head_i"]),int(r["head_j"])] for r in rows])),None

def ranks(x):
    _,indices,counts=np.unique(x,return_inverse=True,return_counts=True)
    return (np.cumsum(counts)-(counts-1)*.5)[indices]

def summarize_ranks(rows):
    grouped=defaultdict(list)
    for r in rows:grouped[r["map_id"],r["t"]].append(r)
    correlations=[];truth_ties=pred_ties=0
    for candidates in grouped.values():
        unique=[]
        for row in candidates:
            a=np.array([row["longitudinal"],row["steering"]])
            if not any(np.max(abs(a-z[0]))<=EPS for z in unique):unique.append((a,row))
        yy=np.array([r["real_return"] for _,r in unique])
        xx=np.array([r["q"] for _,r in unique])
        if np.ptp(yy)<=EPS:truth_ties+=1;continue
        if np.ptp(xx)<=EPS:pred_ties+=1;continue
        ty=ranks(np.round(yy,6));tx=ranks(xx)
        if ty.std()==0:truth_ties+=1;continue
        correlations.append(float(np.corrcoef(ty,tx)[0,1]))
    return dict(states=len(grouped),ranked=len(correlations),true_full_ties=truth_ties,predicted_full_ties=pred_ties,
                mean_spearman=float(np.mean(correlations)) if correlations else None)

@torch.no_grad()
def q_values(agent,z,a):
    return tdmath.two_hot_inv(agent.model.Q(z,a,None,return_type="all"),agent.cfg).squeeze(-1).T

@torch.no_grad()
def compare(pack):
    forks,reason=read_forks()
    out={}; goal_table=[];critic_table=[];fork_table=[]
    for name,path in (("native_2m",NATIVE/"checkpoints/step-02000000.pt"),("ppr_v1_2m",ROOT/"checkpoints/final.pt")):
        checkpoint=torch.load(path,mmap=True,weights_only=False,map_location="cpu")
        if checkpoint["step"]!=2_000_000:raise ValueError(f"Expected 2M weights in {path}")
        agent=TDMPC2(cfg_to_dataclass(OmegaConf.create(dict(BASE,compile=False))))
        agent.load(checkpoint);agent.model.eval().requires_grad_(False)
        g=pack["goal"];x=agent.model.encode(g["obs"].cuda(),None)
        y=tdmath.two_hot_inv(agent.model.reward(x,g["action"].cuda(),None),agent.cfg).flatten().cpu().numpy()
        goal_table.extend(dict(model=name,**r,predicted_reward=float(v)) for r,v in zip(g["records"],y))
        c=pack["critic"];z=agent.model.encode(c["obs"].cuda(),None);a=c["action"].cuda()
        brake=a.clone();brake[:,0]=-1.
        heads=pack["critic_heads"].cuda()
        qp=q_values(agent,z,a);qb=q_values(agent,z,brake)
        diff=(qp-qb).gather(1,heads).mean(1).cpu().numpy()
        ensemble=(qp-qb).mean(1).cpu().numpy()
        for i,(r,d) in enumerate(zip(c["records"],diff)):
            critic_table.append(dict(model=name,**r,ppo_long=float(a[i,0]),common_steering=float(a[i,1]),
                                     q_head_i=int(heads[i,0]),q_head_j=int(heads[i,1]),delta_q=float(d),
                                     five_head_mean_delta=float(ensemble[i])))
        branch={"skipped":True,"reason":reason}
        if forks is not None:
            rows,obs,act,pair=forks
            vals=q_values(agent,agent.model.encode(obs.cuda(),None),act.cuda()).gather(1,pair.cuda()).mean(1).cpu().numpy()
            cand=[dict(model=name,map_id=int(r["map_id"]),t=int(r["t"]),action=r["action"],longitudinal=float(r["longitudinal"]),
                        steering=float(r["steering"]),real_return=float(r["real_return"]),head_i=int(r["head_i"]),
                        head_j=int(r["head_j"]),q=float(value)) for r,value in zip(rows,vals)]
            fork_table.extend(cand)
            branch=dict(all_archived_first_actions=summarize_ranks(cand),
                        three_longitudinal_controls=summarize_ranks([r for r in cand if r["action"]!="selected"]))
        out[name]=dict(weights=str(path),reward=dict(n=len(y),mean=float(y.mean()),max=float(y.max()),n_over_half=int((y>.5).sum()),
            fraction_over_half=float((y>.5).mean())),critic=dict(n=len(diff),mean=float(diff.mean()),median=float(np.median(diff)),
            fraction_positive=float((diff>0).mean()),positive=int((diff>0).sum()),five_head_mean_delta=float(ensemble.mean())),
            branch=branch)
        del checkpoint,agent
    atomic_csv(DEST/"goal-predictions.csv",goal_table);atomic_csv(DEST/"critic-delta.csv",critic_table)
    if fork_table:atomic_csv(DEST/"archived-branch-q.csv",fork_table)
    return out

def main():
    torch.set_num_threads(1);torch.manual_seed(PROBE_SEED);torch.set_float32_matmul_precision("high");torch.backends.cudnn.benchmark=True
    physical=mapping();pack=prepare_inputs()
    models=compare(pack)
    packet=dict(action_mapping=physical,validation_scenes=256,outside_scenes=pack["outside_scenes"],positive_goals=len(pack["goal"]["obs"]),
                nonterminal_population=pack["nonterminal_population"],critic_sample=500,
                critic_negative_signed_speed=sum(r["speed_before_signed"]<0 for r in pack["critic"]["records"]),
                aggregation="same seeded pair of different online Q heads per state; mean of two, paired across actions and models",
                archived_branch_return_policy="shared frozen 1M TD-MPC2 continuation, gamma=0.95, original simulated returns",
                models=models)
    atomic_json(DEST/"summary.json",packet)
    print("Measured 2M probe comparison:",models,flush=True)

if __name__=="__main__": main()
