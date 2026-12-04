"""Resolve and verify the read-only Stage 4 source assets."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

OUT=Path(__file__).resolve().parent
PHYS=OUT.parent
ROOT=PHYS.parents[2]
STAGE1=PHYS/"stage1_partner_dynamics"
SPOWL=PHYS.parent/"native_multiagent_spowl_ddr_v1_struct_enc_10m"
STAGE0=PHYS/"stage0_audit"
SOURCE=SPOWL/"checkpoints/resume.pt"
DIAG=SPOWL/"gradient_diagnostics"
RESULTS=OUT/"results"
DATA=OUT/"data"
MODE="P1_h1_drop15"
EXPECTED="aadd2688d81076e30653738e30c6b32d5db3a064a0dec91795b23866ad1a91d7"
SEED=20261202
HORIZONS=(1,3,5)
MAIN=("A","B","C-R","D-R","C-C","D-C","C-RC","D-RC")
ARCHIVES=sorted((DIAG/"raw").glob("validation-*.npz"))


def read(path):
    return json.loads(path.read_text())


def save(path,data):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False,default=lambda x:x.item())+"\n")
    tmp.replace(path)


def csv_read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def csv_write(path,data):
    tmp=path.with_suffix(".tmp")
    with tmp.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    tmp.replace(path)


def modules():
    for p in (STAGE0,STAGE1,PHYS):
        if str(p) not in sys.path:
            sys.path.insert(0,str(p))
    import experiment_io
    # The original loader prepends archived experiment directories. Restore
    # Stage 1 priority before resolving its study-local helper modules.
    sys.path.remove(str(STAGE1))
    sys.path.insert(0,str(STAGE1))
    return experiment_io


def load_state():
    import torch
    state=torch.load(SOURCE,mmap=True,map_location="cpu",weights_only=False)
    assert state["step"]==state["updates"]==10_000_000
    assert state["buffer"]["_storage"]["_len"]==1_000_000
    return state


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for x in iter(lambda:f.read(1<<25),b""):
            h.update(x)
    return h.hexdigest()


def audit_assets():
    assert digest(SOURCE)==EXPECTED
    state=load_state()
    import torch
    p=STAGE1/"checkpoints"/f"{MODE}.pt"
    assert torch.load(p,map_location="cpu",weights_only=True)["mode"]==MODE
    src=read(STAGE1/"configs/frozen_residual_bounds.json")
    assert src["tau_move"]==.02 and round(src["r_max"],5)==2.33525 and round(src["psi_max"],5)==1.65087
    assert all(not x for x in read(STAGE1/"results/gate1_1_audit.json")["isolation"]["after"]["overlapping_ids"].values())
    assert MODE in read(STAGE1/"configs/Pstar.json")["candidates"]
    assert len(ARCHIVES)==16
    branch=subprocess.check_output(["git","branch","--show-current"],cwd=ROOT,text=True).strip()
    refs=subprocess.check_output(["git","branch","-a"],cwd=ROOT,text=True)
    out=dict(resume=str(SOURCE),sha256=EXPECTED,step=state["step"],updates=state["updates"],
             stage1_candidate=str(p),stage1_sha256=digest(p),frozen_tau=src["tau_move"],
             r_max=src["r_max"],psi_max=src["psi_max"],checked_scene_overlap=0,
             archived_validation_files=len(ARCHIVES),git_branch=branch,
             expected_branch_available="feature/phys-bptt" in refs,working_tree_preserved=True)
    save(RESULTS/"verified_assets.json",out)
    return out


def agent_and_partner():
    import torch
    state=load_state()
    io=modules()
    from continue_training import construction
    from spowl_agent import initialize
    from evaluate_offline import checkpoint
    initialize()
    torch.set_float32_matmul_precision("highest")
    settings=read(PHYS/"configs/calibrated_phys_params.json")
    _,agent=construction(state,settings,"both",0.,False,compile=False)
    agent.model.eval()
    agent.scale.eval()
    partner=checkpoint(MODE)
    partner.eval()
    assert agent.cfg.num_q==agent.safe["num_c"]==5
    assert agent.discount==.95 and agent.cost_discount==.997
    assert abs(float(agent.model.cost_limit)-.2987392118)<1e-7
    assert float(agent.model.lagrange_multiplier)==0 and float(agent.model.penalty_multiplier)==1
    assert agent.cfg.grad_clip_norm==20.
    return agent,partner,state,io
