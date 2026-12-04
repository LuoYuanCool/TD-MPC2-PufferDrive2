"""Aggregate the measured pilot and unlock the other eight native blocks."""
from protocol import CACHE, DESIGN, RES, read, save
from pathlib import Path
if __name__=="__main__":
    e=read(CACHE/"engineering.json")
    assert e["status"]=="PASS"
    d=read(RES/"step4_5b_closedloop_grads.json")
    b=read(CACHE/"virtual_configs.json");assert len(b)==64
    pilot={}
    for p in ("a","b"):
        raw=read(CACHE/f"native_{p}_00.json")
        assert raw["scenes"]==16 and all(c["repeated_baseline_exact"] and c["prefix_obs_max_abs"]<=1e-5 for c in raw["checks"])
        pilot[p]=dict(scenes=16,observed_seconds=raw["total_compute_seconds"],wall_seconds=raw["wall_seconds"],
                      projected_single_worker_seconds_144=9*raw["total_compute_seconds"],replicates=1,checks=raw["checks"])
    out=dict(status="PASS",assets=read(CACHE/"assets.json"),engineering=e,design=DESIGN,benchmark=pilot,
             replay=dict(batch_count=d["batches"],windows_per_batch=d["windows_per_batch"],anchor_sha256=d["replay_anchor_sha256"],overlap=d["eval_overlap_ids"]),
             atomic_cache="native_<phase>_<16-scene block>_offset_<offset>.json; checked block manifests are atomically replaced")
    save(RES/"step4_5_0_preflight.json",out)
    print("4.5.0 PASS", {k:(round(v["observed_seconds"],1),round(v["projected_single_worker_seconds_144"],1)) for k,v in pilot.items()},flush=True)

