"""Prespecified design and shared local I/O for the read-only Step 4.5 experiment."""
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

OUT = Path(__file__).resolve().parent
PHYS = OUT.parent
S4 = PHYS / "stage4_terminal_bootstrap"
sys.path.insert(0, str(S4))
from setup4 import STAGE0, STAGE1, SPOWL, SOURCE, DIAG, EXPECTED, digest, read, save, csv_write
RES = OUT / "results"
CACHE = OUT / "cache"
PLAN = S4 / "data/holdout/plan.json"
COHORT = read(PLAN)["anchors"]
METHODS = ("A_phys", "A_phys_detached", "B_phys", "B_phys_detached")
TARGETS = ("GeoRisk", "smooth_reward", "joint_phys")
RADII = (.025, .05, .1)
FAIR = (("param", .001), ("param", .003), ("kl", .001), ("kl", .005))
SEED = 20261202
W = .05700387805700302
DESIGN = dict(horizon=3, physical_discount=.95, native_reward_discount=.95, native_cost_discount=.997,
              seed=SEED, evaluation_seed=20261119, bootstrap_draws=20000, direction_threshold=1e-10,
              radius_l2_6=RADII, parameter_and_kl=FAIR, kl_relative_tolerance=.001,
              forward_max_abs=1e-6, fd_eps=[1e-3,1e-4], fd_relative_floor=5e-4,
              fd_relative_tolerances=[.08,.18], fd_min_cos=.98, actor_fd_layer_rms=[.01,.10],
              default_inference_precision="native eval high; analytical gradient/behavior KL highest; FD float64",
              targets=TARGETS, methods=METHODS, primary_open_radius=.05, primary_closed_kl=.001,
              native_cost_lower_better=True, clipping="per objective, scene, sign; match min attained sign radius among two-sided feasible methods plus eight random directions, then scale towards base. Zero gradient or blocked sign uses baseline on both sides.",
              random="common random numbers across targets/radii; each anchor has 8 independent action vectors; 4 fixed independent Actor directions reused across all targets; average random outcomes within scene before inference",
              noninferiority_not_claimed=True, meaningful_reward=[.015,.03,.06],meaningful_cost=[.025,.05,.10],
              primary_family="9 planned contrasts, separately by cohort/target/radius or step size/outcome/estimator. All 9 included in one family, no search over settings.",
              p_method="paired sign randomization under the exchangeable sign null, exact for n<=15; above 15 use 20000 common random signs with plus-one p. Right tail for improvement, two-sided absolute; Holm separately for each tail. CIs paired percentile means, unadjusted.",
              promotion="Prioritize joint_phys at delta .05 and common KL .001; require positive corrected evidence on real DDR or discounted cost for P1+BPTT vs random and vs relevant factorial alternatives, same-direction A/B and both smaller radius and unclipped subset supportive, no material opposite-endpoint deterioration. No post-hoc best-setting promotion.")
def phash(pi):
    h=hashlib.sha256()
    for n,p in pi.named_parameters():
        h.update(n.encode()); h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def csvrows(path):
    with path.open(newline="") as f: return list(csv.DictReader(f))

def assets():
    from setup4 import load_state
    f=STAGE1/"checkpoints/P1_h1_drop15.pt"
    actual=digest(SOURCE); p1=digest(f)
    assert actual==EXPECTED and p1=="95fa6e6f706038d68f453ea0102f5b921932b0126f17580b13a34421658d69bc"
    state=load_state()
    config=read(PHYS/"configs/calibrated_phys_params.json")
    assert config==dict(w_geo=W,delta=.1,edge_temperature_m=.12,lane_temperature_m=.24,sat_temperature_m=.12)
    b=read(STAGE1/"configs/frozen_residual_bounds.json")
    assert b["tau_move"]==.02 and abs(b["r_max"]-2.3352522)<1e-7 and abs(b["psi_max"]-1.6508693)<1e-7
    assert len(COHORT)==len({r["scenario_id"] for r in COHORT})==144
    assert all(r["start_distance_m"]>=2 and r["state_id"]==i for i,r in enumerate(COHORT))
    results=dict(model_sha256=actual,partner_sha256=p1,checkpoint=str(SOURCE),partner=str(f),
        environment_steps=state["step"],updates=state["updates"],replay_size=state["buffer"]["_storage"]["_len"],
        physical_params=config,residual_bounds={k:b[k] for k in ("r_max","psi_max","tau_move")},
        scene_manifest=str(PLAN),scene_manifest_sha256=digest(PLAN),development_scenes=len(COHORT))
    save(OUT/"configs/design.json",DESIGN)
    save(CACHE/"assets.json",results)
    print("Frozen SHA-256, 10M steps/updates, 1M replay, 144 development scenarios and physical parameters verified",flush=True)

if __name__=="__main__": assets()
