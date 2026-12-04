"""Read-only provenance and geometry scan of map assets, with paired-SD planning."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
import hashlib
import math
import os
from pathlib import Path
import re
from statistics import NormalDist
import subprocess
import sysconfig
import zipfile
import numpy as np
from protocol import CACHE, COHORT, DESIGN, OUT, PHYS, RES, SPOWL, STAGE0, STAGE1, csvrows, csv_write, read, save

ROOT=PHYS.parents[2]
PUFFER=ROOT.parent/"pufferdrive/PufferDrive"
BASEDIR=PUFFER/"resources/drive/binaries"
DATA=(BASEDIR/"validation").resolve().parent.parent
NATIVE=PHYS.parent/"native_multiagent_tdmpc2"
class MapRow(ct.Structure):
    _fields_=[("id",ct.c_char*17),("track",ct.c_int),("count",ct.c_int),
              *[(k,ct.c_float) for k in ("distance","x","y","vx","vy","heading","gx","gy")],
              ("path_x",ct.c_float*91),("path_y",ct.c_float*91),("valid",ct.c_int*91)]

def static_reader():
    src=OUT/"map_inventory.c";dst=CACHE/"map_inventory.so"
    if not dst.exists() or dst.stat().st_mtime<src.stat().st_mtime:
        ray=PUFFER/"raylib-5.5_linux_amd64"
        paths=[NATIVE,NATIVE/"build",PUFFER/"pufferlib/ocean/drive",ray/"include",Path(sysconfig.get_path("include"))]
        cmd=["gcc","-O2","-fPIC","-DNDEBUG","-shared","-fopenmp","-fvisibility=hidden","-ffunction-sections",
             "-fdata-sections","-Wl,--gc-sections","-Wl,-Bsymbolic-functions","-Wno-implicit-function-declaration",
             *["-I"+str(p) for p in paths],str(src),str(ray/"lib/libraylib.a"),"-lm","-o",str(dst.with_suffix(".tmp"))]
        subprocess.run(cmd,check=True);dst.with_suffix(".tmp").replace(dst)
    f=ct.CDLL(str(dst)).inspect_map;f.argtypes=[ct.c_char_p,ct.POINTER(MapRow)];f.restype=ct.c_int
    return f

def provenance(split,requested):
    zpath=DATA/("pufferdrive_val.zip" if split=="validation" else "training-parallel.zip")
    pattern=re.compile(rb'"scenario_id"\s*:\s*"([^"]+)"')
    mapping={}
    with zipfile.ZipFile(zpath) as z:
        info=sorted([x for x in z.infolist() if x.filename.endswith(".json")],key=lambda x:Path(x.filename).name)
        candidates=[(i,s) for i,s in enumerate(info) if requested is None or i in requested]
        for i,s in sorted(candidates,key=lambda x:x[1].header_offset):
            name=Path(s.filename).stem
            assert re.fullmatch(r"tfrecord-\d+-of-\d+_\d+",name)
            with z.open(s) as src: header=src.read(300)
            m=pattern.search(header);assert m and name.encode() in header
            mapping[i]=(m[1].decode(),split+"/"+name)
    return mapping

def geometry_key(values,resolution):
    return tuple(np.rint(np.asarray(values)/resolution).astype(np.int64).tolist())

def inspect_one(call,split,mid,expected):
    row=MapRow()
    rc=call(os.fsencode(BASEDIR/split/f"map_{mid:03}.bin"),ct.byref(row))
    sid=row.id.decode()
    assert rc>=0 and sid==expected[0],(split,mid,rc,sid,expected)
    base=dict(split=split,map_id=mid,scenario_id=sid,source_record=expected[1],has_target=bool(rc))
    if rc==0:return base
    valid=np.asarray(row.valid,dtype=bool)
    xy=np.column_stack((row.path_x,row.path_y))[valid]
    assert xy.size and np.isfinite(xy).all() and math.isfinite(row.distance)
    x,y,vx,vy,heading,gx,gy=(float(getattr(row,k)) for k in ("x","y","vx","vy","heading","gx","gy"))
    def fingerprint(obj):return hashlib.sha256(str(obj).encode("ascii")).hexdigest()
    start=geometry_key([x,y,vx,vy],[.1,.1,.1,.1])+geometry_key([math.cos(heading),math.sin(heading)],.01)
    endpoints=geometry_key([x,y,gx,gy],.1)
    route=np.rint(xy/.1).astype("<i8")
    return base|dict(target_track_id=row.track,distance=row.distance,initial_fingerprint=fingerprint(start),
             route_fingerprint=hashlib.sha256(route.tobytes()).hexdigest(),endpoints_fingerprint=fingerprint(endpoints))

def known_history():
    fixed=read(SPOWL/"evaluations/full_spowl/step-10000000.json")["scenarios"]
    fixed_by={r["scenario_id"]:r for r in fixed}
    train_rows=[csvrows(STAGE1/"data"/f"{name}_episodes.csv") for name in ("train","holdout")]
    probes=read(STAGE0/"data/probe_manifest.json")["scenes"]
    split_probe=read(STAGE0/"results/stage0_partner_matching.json")
    sets=[set(r["scenario_id"] for r in batch) for batch in train_rows]
    sets+=[set(split_probe[k]) for k in ("calibration_scenarios","holdout_scenarios")]+[set(fixed_by)]
    assert [len(s) for s in sets]==[807,202,60,36,256] and len(set.union(*sets))==sum(map(len,sets))
    train_ids={int(r["map_id"]):r["scenario_id"] for r in train_rows[0]+train_rows[1]+probes}
    official=set()
    old=PUFFER.parent/"experiments/ppo_continuous_baseline"
    for f in sorted(old.glob("**/*-scenes.csv")):
        official|={r["scenario_id"] for r in csvrows(f)}
    # SPI-CED uses its own map directory/index namespace. Only explicit scenario
    # IDs (or IDs read from its own binary headers) can be compared across datasets.
    spiced=PUFFER.parent/"experiments/spiced_ppo_continuous"
    rows=set()
    spice_mapids=set()
    for file in sorted((spiced/"evaluations").glob("*.json")):
        for mode in read(file).get("modes",{}).values():
            for k in mode.get("map_ids",[]):spice_mapids.add(int(k))
            for r in mode.get("per_scene",[]):
                if isinstance(r,dict) and r.get("scenario_id"):rows.add(str(r["scenario_id"]))
    bins=Path("/mnt/data16T/liangshuang-pufferdrive/spiced-binaries")
    # Read the original SPI-CED validation archive paths from its local run setup.
    val=next((f for f in (bins/"validation",bins/"val") if f.is_dir()),None)
    if val is not None:
        for i in spice_mapids:
            fp=val/f"map_{i:03}.bin"
            if fp.exists():
                with fp.open("rb") as f:tag=f.read(16).rstrip(b"\0")
                if re.fullmatch(b"[0-9a-f]{1,16}",tag):rows.add(tag.decode())
    return fixed_by,train_ids,set.union(*sets),official,rows

def run_pool():
    fixed,train_ids,mandatory,official,spice=known_history()
    f=static_reader()
    allrows={}
    for split,ids in (("training",set(train_ids)),("validation",None)):
        path=CACHE/("inventory_"+split+".json")
        if path.exists():rows=read(path)
        else:
            mapping=provenance(split,ids)
            mbins={int(p.stem.split("_")[1]) for p in (BASEDIR/split).glob("map_*.bin")}
            assert (set(mapping)==mbins if ids is None else set(mapping)==ids<=mbins)
            with ThreadPoolExecutor(max_workers=8) as ex:
                rows=list(ex.map(lambda item:inspect_one(f,split,*item),sorted(mapping.items())))
            save(path,rows)
        allrows[split]=rows
        print("Read-only map inventory",split,len(rows),flush=True)
    val,train=allrows["validation"],allrows["training"]
    for r in train:assert r["scenario_id"]==train_ids[r["map_id"]]
    fxcount=0;maxerr=0.
    for r in val:
        if r["scenario_id"] in fixed:
            ref=fixed[r["scenario_id"]]
            assert r["target_track_id"]==ref["target_track_id"] and r["map_id"]==ref["map_id"]
            maxerr=max(maxerr,abs(r["distance"]-ref["start_goal_distance"]))
            assert (r["distance"]<2)==ref["starts_inside_goal_radius"]
            fxcount+=1
    assert fxcount==256 and maxerr<1e-4,(fxcount,maxerr)
    keyset=("scenario_id","source_record","initial_fingerprint","route_fingerprint","endpoints_fingerprint")
    def screen(banned):
        known=[r for r in train+val if r["scenario_id"] in banned]
        index={k:{r[k] for r in known if k in r} for k in keyset}
        accepted=[];reasons=Counter()
        for r in val:
            if r["scenario_id"] in banned:
                reasons["previous_scene"]+=1;continue
            if not r["has_target"]:
                reasons["no_official_target"]+=1;continue
            if r["distance"]<2:
                reasons["starts_inside_2m"]+=1;continue
            hit=next((k for k in keyset if r[k] in index[k]),None)
            if hit is not None:reasons["duplicate_"+hit]+=1;continue
            accepted.append(r)
            for k in keyset:index[k].add(r[k])
        assert len(accepted)+sum(reasons.values())==len(val)
        return accepted,dict(reasons)
    specific,r0=screen(mandatory)
    broader,r1=screen(mandatory|official|spice)
    def take(rows): return [{k:r[k] for k in ("scenario_id","source_record","map_id","target_track_id","distance","initial_fingerprint","route_fingerprint","endpoints_fingerprint")} for r in rows]
    val_ids={r["scenario_id"] for r in val}
    csv_write(CACHE/"unused_validation_candidates.csv",take(broader))
    return dict(validation_maps=len(val),public_history_sets=dict(fixed=256,replay_train=807,replay_holdout=202,probe_calibration=60,probe_holdout=36),
        explicitly_required_pool=len(specific),explicit_exclusions=r0,conservative_known_history_pool=len(broader),
        conservative_exclusions=r1,known_official_PPO_validation_ids=len(official&val_ids),known_spiced_validation_ids=len(spice&val_ids),
        new_historical_ids_beyond_required_on_validation=len((official|spice)&val_ids-mandatory),
        pool_used_for_planning=len(broader),source="checked original processed WOMD JSON scenario_id against binary header, keyed by split/tfrecord shard/record ordinal",
        independence_limit="Record-level source identity is available. The processed WOMD files lack underlying drive-log/context IDs; independence at whole-drive level is unverified.",
        geometry="Native target chosen with existing C routines without stepping. Reject any duplicate initial x/y/vx/vy (0.1 m or m/s), heading vector (0.01), entire valid target xy route (0.1 m) or ordered start/goal endpoints (0.1 m).",
        matched_historical_fixed=fxcount,largest_native_fixed_distance_error=maxerr,confirmed_unseen_interventions=0,
        candidate_manifest="cache/unused_validation_candidates.csv")

def power_rows(o,b):
    z=NormalDist()
    def needed(sd,delta,alpha):
        if sd is None or sd<=0:return None
        return max(2,math.ceil(((z.inv_cdf(1-alpha)+z.inv_cdf(.8))*sd/delta)**2))
    wanted={"B_minus_A","B_minus_Bd","B_minus_Random","interaction"}
    reports=[]
    for phase,source in (("4.5A",o),("4.5B",b)):
        for r in source["contrasts"]:
            if r["scope"]!="all" or r["contrast"] not in wanted:continue
            if phase=="4.5A" and r["metric"] not in ("full_native_ddr","full_native_cost"):continue
            if phase=="4.5B" and r["metric"] not in ("ddr","cost_to_go","safe_success"):continue
            if r["metric"] in ("full_native_ddr","ddr"):deltas=DESIGN["meaningful_reward"]
            elif r["metric"]=="safe_success":deltas=[2,5,10]
            else:deltas=DESIGN["meaningful_cost"]
            desc={k:r[k] for k in ("target","delta","estimator","step_family","step_target","metric","contrast","sd") if k in r}
            for delta in deltas:
                n=needed(r["sd"],delta,.05/9)
                reports.append(dict(phase=phase,**desc,meaningful_effect=delta,n_nominal=needed(r["sd"],delta,.05),
                    n_family_protected=n,within_200=n<=200 if n else None,within_256=n<=256 if n else None))
    return reports
if __name__=="__main__":
    a=read(RES/"step4_5a_openloop_summary.json");b=read(RES/"step4_5b_summary.json")
    audit=run_pool()
    plans=power_rows(a,b)
    for r in plans:
        r["fits_empirical_pool"]=r["n_family_protected"]<=audit["pool_used_for_planning"] if r["n_family_protected"] else None
    save(RES/"step4_6_power_and_pool_audit.json",dict(pool=audit,power=plans,
         power_model="Normal paired-mean planning, improvement one-sided, 80% power. Both nominal alpha .05 and conservative .05/9 for the nine Holm contrasts. SD from 144 development scenes. No estimate when empirical SD is zero. Rare/very skewed outcomes and a small computed n require caution.",
         independent_confirmations_run=0))
    print("Power rows",len(plans),"candidate pool",audit["pool_used_for_planning"],flush=True)

