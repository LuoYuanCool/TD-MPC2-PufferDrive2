"""Frozen Stage 0 matching and own-body motion targets."""
import numpy as np
from stage1_paths import STAGE0,read,stage0_imports

matcher,probe=stage0_imports()
MATCH=read(STAGE0/"results/stage0_partner_matching.json")
PARAMS=matcher.Params(**MATCH["frozen_parameters"])
DIMENSIONS=np.asarray(MATCH["features"]["gate"]["gate_m"])


def steps(a,b,motion):
    shift,yaw=motion
    p=matcher.rotate(b[...,:2]*50.,yaw)+shift-a[...,:2]*50.
    heading=matcher.rotate(b[...,4:6],yaw)
    f=a[...,4:6]
    left=np.stack((-f[...,1],f[...,0]),-1)
    dx=np.sum(p*f,-1)
    dy=np.sum(p*left,-1)
    dyaw=np.arctan2(np.sum(heading*left,-1),np.sum(heading*f,-1))
    dv=(b[...,6]-a[...,6])*100.
    c,s=np.cos(dyaw),np.sin(dyaw)
    return np.stack((dx,dy,dyaw,dv),-1),np.stack((c*dx+s*dy,c*dy-s*dx,dyaw,dv),-1)


def associations(a,b,motion):
    return matcher.match(matcher.pair_features(a,b,motion,DIMENSIONS),PARAMS)
