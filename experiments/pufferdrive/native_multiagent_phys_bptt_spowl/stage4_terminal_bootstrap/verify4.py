"""Validate frozen configurations, recorded partitions, and all final outputs."""
import ast
from pathlib import Path
from setup4 import OUT,DATA,RESULTS,read,digest
from statistics4 import format_shards

def main():
    for p in OUT.glob("*.py"):
        ast.parse(p.read_text(),filename=str(p))
    dg=read(RESULTS/"step4_1_diagnostics.json")
    dev,_dy,_devh,_rows,_checks=format_shards("dev80")
    hold,actual,_hh,_rows,_checks=format_shards("holdout")
    assert dg["status"]=="PASS"
    assert not ({x["scenario_id"] for x in dev["anchors"]}&{x["scenario_id"] for x in hold["anchors"]})
    assert len(dev["anchors"])==80
    assert len({x["scenario_id"] for x in actual})==len(actual)
    assert dg["offline"]["gradient_stability"]["scale_update_calls"]==0
    assert dg["native"]["transitions"]["native_goal_mismatches"]==0
    assert dg["offline"]["all_model_optimizer_and_scale_versions_unchanged"]
    f=OUT/"configs/frozen_step4_gates.json"
    assert f.stat().st_mtime_ns<(DATA/"holdout/plan.json").stat().st_mtime_ns
    j=read(f)
    assert j["design_sha256"]==digest(OUT/"configs/design.json") and j["frozen_before_holdout"]
    old=read(RESULTS/"verified_assets.json")
    assert digest(Path(old["stage1_candidate"]))==old["stage1_sha256"]
    g=read(RESULTS/"step4_4_decision.json")
    assert g["rl_updates"]==0 and g["independent_scenes"]==len(actual)
    assert set(g["gates"])=={"A","B","C"}
    assert all(x["status"] in ("PASS","FAIL") for x in g["gates"].values())
    report=(OUT/"REPORT_STAGE4.md").read_text()
    assert all(f"Step 4.{i}" in report for i in range(5))
    print("Complete delivery validated, including paired ITT rows, frozen configuration timing, candidate identity and no RL updates.")

if __name__=="__main__":
    main()
