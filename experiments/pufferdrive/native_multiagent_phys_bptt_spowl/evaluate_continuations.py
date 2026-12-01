"""Run the original unchanged SPOWL evaluator for each independently saved policy."""
import argparse
import importlib.util

from experiment_io import OUT, SPOWL, dump, read


def main():
    p=argparse.ArgumentParser()
    p.add_argument("run",choices=("SPOWL_10M","TD_MPC2_10M","B0_spowl_cont","B1_phys_bptt","B2_phys_detached"))
    p.add_argument("mode",choices=("actor_only","reward_mppi","full_spowl","baseline"))
    a=p.parse_args()
    assert (a.run=="TD_MPC2_10M")== (a.mode=="baseline")
    if not read(OUT/"results/gate1_summary.json")["passed"]:
        raise SystemExit("Gate 1 has not authorized continuation evaluation")
    base=a.run in ("SPOWL_10M","TD_MPC2_10M")
    step=10_000_000 if base else 10_200_000
    spec=importlib.util.spec_from_file_location("unchanged_spowl_eval",SPOWL/"evaluate.py")
    evaluator=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    root=OUT/a.run
    if a.run=="SPOWL_10M":
        ck=root/"checkpoints/final.pt"
        ck.parent.mkdir(parents=True,exist_ok=True)
        if not ck.is_symlink():
            ck.symlink_to(SPOWL/"checkpoints/final.pt")
    existing=root/"evaluations"/a.mode/f"step-{step:08d}"
    capture_cost=a.run=="B2_phys_detached"
    by_scene=existing.with_name(existing.name+"-cost-by-scene.json")
    if (existing.with_suffix(".json").is_file() and existing.with_suffix(".csv").is_file()
            and (not capture_cost or by_scene.is_file())):
        return
    evaluator.ROOT=root
    if not capture_cost:
        evaluator.evaluate(step,a.mode)
        return
    old=evaluator.budget_statistics
    statistics=[]
    def keep_cost(events,limit):
        statistics.append([old([series],limit) for series in events])
        return old(events,limit)

    evaluator.budget_statistics=keep_cost
    evaluator.evaluate(step,a.mode)
    rows=read(existing.with_suffix(".json"))["scenarios"]
    stats,subset=statistics
    assert len(rows)==len(stats)==256 and len(subset)==224
    dump(by_scene,[dict(scenario_id=row["scenario_id"],target_track_id=row["target_track_id"],
                       mean=v["mean"],violation_rate=v["violation_rate"])
                   for row,v in zip(rows,stats,strict=True)])


if __name__=="__main__":
    main()
