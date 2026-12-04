"""Validate the requested deliverables against the frozen design and cohort."""
from collections import Counter
from protocol import CACHE, COHORT, DESIGN, FAIR, METHODS, OUT, RADII, RES, SEED, SOURCE, STAGE1, TARGETS, csvrows, digest, read, save
from statistics45 import CLOSED_METRICS, CONTRASTS, OPEN_METRICS, SCOPES

def main():
    pre=read(RES/"step4_5_0_preflight.json")
    assert pre["status"]=="PASS"
    g=read(RES/"step4_5b_closedloop_grads.json");assert g["nonfinite_entries"]==0 and not g["eval_overlap_ids"]
    a=read(RES/"step4_5a_openloop_summary.json");b=read(RES/"step4_5b_summary.json")
    ra=csvrows(RES/"step4_5a_openloop_native.csv");rb=csvrows(RES/"step4_5b_virtual_update.csv")
    n=len(COHORT);assert n==144
    def identities(rows):
        return {(r["scenario_id"],int(r["target_track_id"])) for r in rows}
    assert identities(ra)==identities(rb)=={(r["scenario_id"],r["target_track_id"]) for r in COHORT}
    assert len(ra)==a["records"]==n*len(RADII)*len(TARGETS)*12
    assert len(rb)==b["raw_rows"]==n*65
    assert a["restore_checks"]["parts"]==b["source_checks"]["count"]
    for s in ("all","moving",*tuple(k for k in SCOPES if k not in ("all","moving"))):
        assert a["scope_counts"][s]==int(SCOPES[s].sum())
    assert len(a["contrasts"])==len(TARGETS)*len(RADII)*2*(len(SCOPES)+1)*len(OPEN_METRICS)*len(CONTRASTS)
    assert len(b["contrasts"])==len(TARGETS)*len(FAIR)*len(CLOSED_METRICS)*len(CONTRASTS)
    for r in a["contrasts"]+b["contrasts"]:
        if r["n"]==0:continue
        for k in ("p_one","p_one_holm","p_two","p_two_holm"):assert 0<=r[k]<=1
        for k in ("p_one","p_two"):assert r[k+"_holm"]>=r[k]
        assert r["lo"]<=r["hi"]
    max_error=max(abs(r["replay_kl"]/r["step_target"]-1) for r in b["fairness"] if r["step_family"]=="kl")
    assert max_error<DESIGN["kl_relative_tolerance"]
    plan=read(RES/"step4_6_power_and_pool_audit.json")
    assert plan["independent_confirmations_run"]==0 and plan["pool"]["matched_historical_fixed"]==256
    assert len(csvrows(CACHE/"unused_validation_candidates.csv"))==plan["pool"]["pool_used_for_planning"]
    assert digest(SOURCE)==pre["assets"]["model_sha256"]
    assert digest(STAGE1/"checkpoints/P1_h1_drop15.pt")==pre["assets"]["partner_sha256"]
    report=(OUT/"REPORT_STAGE4_5.md").read_text()
    assert all(s in report for s in ("机制开发场景","4.5A","4.5B","2×2","功效","共同 KL"))
    save(CACHE/"verified_delivery.json",dict(n=n,open_records=len(ra),closed_records=len(rb),
        full_sha256_unchanged=True,partner_sha256_unchanged=True,match_by_scene_and_target=True,
        kl_relative_maximum_error=max_error,grad_updates=0,step46_native_interventions=0,
        closed_raw_config_count=65,bootstrap=DESIGN["bootstrap_draws"]))
    print("Delivery verified",len(ra),"open rows,",len(rb),"closed rows, unchanged assets, 0 updates, 0 Step 4.6 interventions.")
if __name__=="__main__":main()

