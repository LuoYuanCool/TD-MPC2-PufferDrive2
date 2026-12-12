"""Compare closed-loop policies on identical first-life vehicles using scene-clustered resampling."""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
PROTOCOL = json.loads((ROOT / "configs/analysis_protocol.json").read_text())
MEASURES = {
    "safe_success_rate": ("safe_success", None, 100),
    "reached_rate": ("success", None, 100),
    "collision_rate": ("collision", None, 100),
    "offroad_rate": ("offroad", None, 100),
    "timeout_rate": ("timeout", None, 100),
    "dnf_rate": ("dnf", None, 100),
    "route_completion": ("route_completion", None, 100),
    "average_speed": ("average_speed", None, 1),
    "collisions_per_km": ("collision_events", "distance_m", 1000),
    "offroads_per_km": ("offroad_events", "distance_m", 1000),
    "ddr_v3_return": ("ddr_v3_return", None, 1),
    "native_return": ("native_return", None, 1),
    "episode_cost": ("episode_cost", None, 1),
}
def num(value):
    if value in ("True", "False"):
        return int(value == "True")
    return float(value)

def read_vehicles(path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    index = {(r["scenario_id"], int(r["track_id"])): r for r in rows}
    if not rows or len(rows) != len(index):
        raise ValueError(f"Missing or duplicate scenario/track pairs in {path}")
    return index

def compare(candidate, baseline, scope, *, fixed=True, matched_background=False):
    a,b = map(read_vehicles, [candidate, baseline])
    if a.keys() != b.keys():
        raise ValueError(f"Different vehicle sets: {candidate}, {baseline}")
    fields = ["map_id", "entity_index", "is_target", "start_goal_distance", "starts_inside_goal_radius"]
    for k in a:
        row_fields = fields
        if matched_background and a[k]["is_target"] == "False":
            row_fields = fields + ["w_progress", "w_risk", "w_comfort"]
        if any(a[k][f] != b[k][f] for f in row_fields):
            raise ValueError(f"Unpaired initial state or background preference: {k}")
    keys = sorted(k for k in a if scope=="all_agents" or
                  (a[k]["is_target"]=="True" and (scope=="target_all" or a[k]["starts_inside_goal_radius"]=="False")))
    if fixed and len(keys)!={"all_agents":1802,"target_all":256,"target_outside":224}[scope]:
        raise ValueError(f"Unexpected denominator {len(keys)} for {scope}")
    scene_names,groups=np.unique([k[0] for k in keys],return_inverse=True)
    n=len(scene_names)
    fields=list(dict.fromkeys(f for num_field,den_field,_ in MEASURES.values() for f in (num_field,den_field)))
    matrix=np.zeros((n,2,len(fields)),dtype=np.float64)
    for j,idx in enumerate((a,b)):
        values=np.array([[num(idx[k][f]) if f else 1 for f in fields] for k in keys])
        np.add.at(matrix[:,j],groups,values)
    total=matrix.sum(0)
    rng=np.random.default_rng(PROTOCOL["seed"])
    reps=PROTOCOL["bootstrap_replicates"]
    draws=np.empty((reps,2,len(fields)))
    for start in range(0,reps,400):
        weights=rng.multinomial(n,np.full(n,1/n),size=min(400,reps-start))
        draws[start:start+len(weights)]=(weights @ matrix.reshape(n,-1)).reshape(len(weights),2,-1)
    metrics={}
    for name,(v,d,scale) in MEASURES.items():
        i,j=fields.index(v),fields.index(d)
        valid=np.all(draws[:,:,j]>0,axis=1)
        per=draws[valid,:,i]/draws[valid,:,j]*scale
        ci=np.quantile(per[:,0]-per[:,1],[.025,.975]).tolist() if len(per) else None
        point=total[:,i]/total[:,j]*scale
        metrics[name]=dict(candidate=point[0],baseline=point[1],delta=point[0]-point[1],ci95=ci)
    def wins(field):
        aa=np.array([a[k][field]=="True" for k in keys]);bb=np.array([b[k][field]=="True" for k in keys])
        gained=int((aa & ~bb).sum()); lost=int((~aa & bb).sum())
        return dict(rescued=gained,lost=lost,net=gained-lost,both=int((aa & bb).sum()),neither=int((~aa & ~bb).sum()))
    return dict(vehicles=len(keys),scenes=n,scope=scope,candidate_csv=str(candidate),baseline_csv=str(baseline),
                metrics=metrics,safe_arrivals=wins("safe_success"),arrivals=wins("success"))

def write_json(path,value):
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
    tmp.replace(path)

def write_rows(path,rows):
    if not rows:raise ValueError(f"No records for {path}")
    keys=list(dict.fromkeys(k for r in rows for k in r))
    tmp=path.with_suffix(path.suffix+".tmp")
    with tmp.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)
