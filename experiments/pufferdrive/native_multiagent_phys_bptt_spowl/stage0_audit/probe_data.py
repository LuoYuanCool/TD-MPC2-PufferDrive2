"""Interpret the native observer's frozen per-frame captures in NumPy."""
import numpy as np
from common_audit import DATA, read


def probe_data():
    manifest=read(DATA/"probe_manifest.json")
    yield manifest
    for row in manifest["scenes"]:
        with np.load(DATA/row["file"]) as f:
            yield row,dict(f)


def valid_steps(d):
    return ~(d["term"]|d["trunc"]) & (d["world"][:-1,0,7]==-1) & (d["world"][1:,0,7]==-1)


def partner(obs):
    return obs[...,8:225].reshape(*obs.shape[:-1],31,7)


def seen(d,t):
    return {int(s):i for i,s in enumerate(d["slot"][t]) if s>=0}


def worlds(d,t):
    return {int(r[0]):r for r in d["world"][t,1:] if r[18]>=0}


def group(row):
    return ("vehicle","pedestrian","cyclist")[int(row[1])-1] if row[2] else "expert_static" if row[3] else "static"


def quant(v):
    x=np.asarray(v)
    if len(x)==0:
        return dict(n=0,p50=None,p90=None,p95=None,p99=None,max=None)
    assert np.isfinite(x).all()
    return dict(n=len(x),**dict(zip(("p50","p90","p95","p99","max"),map(float,np.percentile(x,[50,90,95,99,100])))))


def rate(n,d):
    return dict(numerator=int(n),denominator=int(d),rate=float(n/d) if d else None)
