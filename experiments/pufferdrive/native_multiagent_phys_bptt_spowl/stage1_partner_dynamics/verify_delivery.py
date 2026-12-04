"""Verify the persisted Stage 1 artifacts without running a model."""
import ast
from stage1_paths import DATA,MODES,OUT,RESULTS,STAGE0,read,read_rows


def main():
    for f in OUT.glob("*.py"):
        ast.parse(f.read_text(),filename=str(f))
    first,second,third=(read(RESULTS/name) for name in
         ("gate1_1_audit.json","gate1_2_training.json","gate1_3_evaluation.json"))
    old=read(STAGE0/"results/stage0_replay_sequence_audit.json")
    assert first["source"]["sha256"]==old["sha256"]
    assert all(not v for v in first["isolation"]["after"]["overlapping_ids"].values())
    splits={s:{x["scenario_id"] for x in read_rows(DATA/f"{s}_episodes.csv")} for s in ("train","holdout")}
    for s in splits:
        assert len(splits[s])==first["isolation"]["after"]["sizes"][f"Replay {s}"]["scenarios"]
    assert not splits["train"]&splits["holdout"]
    assert first["status"]==second["status"]=="PASS"
    assert third["complete"] and third["status"] in ("PASS","FAIL")
    assert third["rl_updates"]==0 and not third["terminal_bootstrap_in_model"]
    for name in MODES:
        if name!="P0":
            assert (OUT/"checkpoints"/f"{name}.pt").stat().st_size>0
            assert second["models"][name]["runs"][-1]["optimization_steps"]==2560
        measures=third["findings_by_model"][name]
        for s in ("holdout","probe"):
            assert set(measures[s]["by_frame"])=={"1","3","5"}
        for h in ("1","2","3"):
            z=measures["probe"]["maxpool"][h]
            assert z["true_temporal_flip"]==third["findings_by_model"]["P0"]["probe"]["maxpool"][h]["true_temporal_flip"]
    candidates=read(OUT/"configs/Pstar.json")
    checked=read(OUT/"checkpoints/Pstar.json")
    assert candidates==third["selection"] and set(checked["checkpoints"])==set(candidates["candidates"])
    assert not candidates["fixed_validation_used_for_selection"]
    native=third["native"]
    assert native["anchors"]==80 and native["bootstrap"]==20_000 and native["common_perturbation_radius"]
    assert sum(x["identical_control_branches"] for x in native["snapshot_checks"])==240
    assert native["fixed_validation_used_only_after_selection"]
    if candidates["candidates"]:
        f=third["temporal_factorial"]["results"]
        assert f["batches"]==32 and f["spowl_historical_norm_max_difference"]==0 and f["weights_unchanged"]
        assert set(f["models"])==set(candidates["candidates"])
    report=(OUT/"REPORT_STAGE1.md").read_text()
    assert all(k in report for k in ("Gate 1.1","Gate 1.2","Gate 1.3","固定 80 锚点"))
    print("Stage 1 deliverables verified. Fixed-validation selection is excluded. No RL updates or terminal bootstrap.",flush=True)


if __name__=="__main__":
    main()
