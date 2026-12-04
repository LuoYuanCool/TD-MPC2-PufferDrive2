"""Fixed-scenario learning curves and paired six-model estimates; no simulator required."""
import argparse
import json
import shutil
import sys
from pathlib import Path
from unittest.mock import patch

ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent
P0=BASE/"native_multiagent_ppo_ddr_v1_10m"
P1=BASE/"native_multiagent_ppo_ddr_v1_nolstm_10m"
P2=BASE/"native_multiagent_ppo_ddr_v1_flatmlp_10m"
TD=BASE/"native_multiagent_ddr_v1"
sys.path.insert(0,str(P0))
import paired_results as paired

SOURCES=dict(P0=P0/"per_scene_10m.csv",P1=P1/"per_scene_10m.csv",P2=P2/"per_scene_10m.csv",
             TD_MPPI=TD/"per_scene_10m_mppi.csv",TD_Actor=TD/"per_scene_10m_actor.csv",
             PPO_Native=BASE/"native_multiagent_ppo_10m/per_scene_10m.csv")
CONTRASTS=(("p0_minus_p1","P0","P1"),("p1_minus_p2","P1","P2"),("p2_minus_td_mppi","P2","TD_MPPI"),
           ("p2_minus_td_actor","P2","TD_Actor"))


def finish(root):
    done=paired.read(root/"logs/complete.json");cfg=paired.read(root/"configs/resolved.json")
    assert done["measured_target_steps"]==done["ego_steps"]==10_000_000 and done["optimizer_steps"]==80_000
    identity,_=paired.load_csv(SOURCES["P0"])
    history={}
    previous=0
    with (root/"logs/rollouts.jsonl").open() as f:
        for line in f:
            r=json.loads(line)
            assert r["ego_steps"]-previous==4000
            previous=r["ego_steps"]
            if previous in paired.MILESTONES:history[previous]=r
    curve=[]
    for step in paired.MILESTONES:
        path=root/"evaluations"/f"step-{step:08d}.csv"
        metrics=paired.performance(paired.load_csv(path,identity)[1])
        m=paired.read(path.with_suffix(".json"))
        assert m["evaluation_seed"]==20261119 and m["metrics"]["successes"]==metrics["successes"]
        curve.append(dict(ego_steps=step,**metrics,**{k:history[step][k] for k in (*paired.DIAGNOSTICS,"training_seconds","elapsed_seconds")}))
    paired.save_csv(root/"learning_curve.csv",curve)
    tmp=root/"per_scene_10m.tmp";shutil.copyfile(root/"evaluations/step-10000000.csv",tmp);tmp.replace(root/"per_scene_10m.csv")
    paired.save_json(root/"summary.json",dict(architecture=cfg["policy_class"],config=cfg,training=done,learning_curve=curve,
        per_scene_10m=str(root/"per_scene_10m.csv"),paired_ablation=str(root/"paired_ablation.json")))
    print(root.name,curve[-1],flush=True)


def joint():
    identities,table=paired.load_csv(SOURCES["P0"])
    tables={k:paired.load_csv(path,identities)[1] for k,path in SOURCES.items()}
    with patch.object(paired,"CONTRASTS",CONTRASTS):
        result=paired.paired_bootstrap(tables,table["outside"])
    value=dict(source_csv={k:str(p) for k,p in SOURCES.items()},performance={k:paired.performance(v) for k,v in tables.items()},
               comparisons=result,replicates=paired.REPLICATES,seed=paired.BOOTSTRAP_SEED,
               design="Seed 1. Paired percentile bootstrap within the 256 fixed scene/target pairs and separately the 224 outside-goal pairs. Rate differences in percentage points, native episode return in raw units.",
               architecture_note="P2 uses the actual TD-MPC2 raw state encoder, including its final 512-dim SimNorm(8). P2 PPO heads are the same functional heads on 512 inputs. P1-P2 includes representation width and activations; PPO vs TD-MPC2 also includes optimizer/loss/planning/discount settings.")
    for target in (P1,P2):paired.save_json(target/"paired_ablation.json",value)
    print("Paired bootstrap complete",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=["p1","p2","joint"])
    name=p.parse_args().stage
    if name=="joint":joint()
    else:finish(P1 if name=="p1" else P2)
