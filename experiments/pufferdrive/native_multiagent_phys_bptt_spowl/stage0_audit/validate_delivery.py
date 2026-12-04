"""Cross-check the five persisted result files and traceability of their counts."""
import ast
import csv
from common_audit import DATA, OUT, RESULTS, read


def main():
    for file in OUT.glob("*.py"):
        ast.parse(file.read_text(),filename=str(file))
    names=("replay_sequence_audit","neighbor_dynamics","partner_matching","visibility","gradient_factorial")
    r,n,m,v,g=(read(RESULTS/f"stage0_{name}.json") for name in names)
    trace=read(RESULTS/"stage0_zero_risk_trace.json")
    p=read(DATA/"probe_manifest.json")
    validation=read(OUT.parent.parent/"native_multiagent_spowl_ddr_v1_struct_enc_10m"/
                    "evaluations/full_spowl/step-10000000.json")
    ids={x["scenario_id"] for x in p["scenes"]}
    hidden={x["scenario_id"] for x in validation["scenarios"]}
    assert len(hidden)==256 and len(ids)==len(p["scenes"])==96 and not ids&hidden
    assert set(m["calibration_scenarios"])|set(m["holdout_scenarios"])==ids
    assert not set(m["calibration_scenarios"])&set(m["holdout_scenarios"])
    assert abs(p["seconds"]-n["probe_seconds"])==0 and p["seconds"]<=120
    sa,sb=(DATA/f"replay_{k}_episodes.csv" for k in ("train","holdout"))
    with sa.open() as file:
        train={x["scenario_id"] for x in csv.DictReader(file)}
    with sb.open() as file:
        hold={x["scenario_id"] for x in csv.DictReader(file)}
    assert not train&hold and not (train|hold)&hidden
    assert [a["sampled"] for a in r["horizons"].values()]==[12000]*3
    assert r["steps"]==r["updates"]==10_000_000 and len(r["sha256"])==64
    assert v["horizons"]["1"]["counts"]["windows"]==n["valid_nonterminal_frames"]
    assert g["batches"]==len(g["per_batch"])==32
    assert g["forward_bitwise_equal"] and g["endpoints_bitwise_equal"] and g["encoder_grads_all_none"]
    assert max(g["historical_statistics_max_absolute_differences"].values())==0
    assert g["parameter_optimizer_versions_unchanged"]
    assert trace["observed_error_reproduced"] and trace["unexplained_absolute_difference"]==0
    for data in g["maxpool"]["by_dataset_and_horizon"].values():
        for metric,detail in data["per_channel"].items():
            assert sum(x["numerator"] for x in detail)==data[metric]["numerator"]
            assert sum(x["denominator"] for x in detail)==data[metric]["denominator"]
    report=(OUT/"REPORT_STAGE0.md").read_text()
    assert "下一阶段的七个工程决策" in report and all(x in report for x in ("PASS","FAIL"))
    assert all(f"results/stage0_{s}.json" in report for s in names)
    print("Five persisted JSON files, source syntax, disjoint scenario lists, historical gradient equality, "
          "per-channel totals, numerical failure trace and report links verified.",
          flush=True)


if __name__=="__main__":
    main()
