"""Inventory validation coverage by recomputing the public v2 interaction features.
A numerical match is an overlap candidate only, never authority for a full split.
Original JSON has no exit_lanes. Do not invent connectivity or scenario identities.
"""
from pathlib import Path
import os, sys, time, json, csv, ctypes, math, multiprocessing as mp
import numpy as np
from pufferlib.ocean.drive.drive import save_map_binary
import pufferlib.ocean.benchmark.extract_benchmark as ex
W=Path(os.environ['W'])
A=Path(os.environ['A'])/'coverage'
SRC=W/'processed/validation'
files=sorted(SRC.glob('*.json'))
lib=ctypes.CDLL(str(Path(os.environ['B'])/'crossings.so'))
lib.count.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p]
lib.count.restype=ctypes.c_int
def scan(i):
    global pts,valid,okay
    src=files[i]
    dst=A/f'map_{i:06d}.bin'
    out=A/f'{i:06d}.json'
    if out.exists() and dst.exists():return
    j=json.loads(src.read_bytes())
    save_map_binary(j,dst,i)
    sc=ex.load_binary_file(str(dst))
    assert sc is not None
    ag=[a for a in sc.entities if a.is_agent]
    assert all(a.array_size==91 for a in ag)
    pts=np.array([[a.traj_x,a.traj_y,a.traj_vx,a.traj_vy] for a in ag],dtype=np.float32,order='C')
    valid=np.array([a.traj_valid for a in ag],dtype=np.uint8,order='C')
    okay=np.array([not 0<=ex.get_agent_goal_distance(a)<10 for a in ag],dtype=np.uint8)
    scores=ex.compute_all_ego_scores(sc,10.0)
    result=dict(i=i,source=src.name,sid=j['scenario_id'],sdc=sc.sdc_track_index,exits=sum(len(r.get('exit_lanes',[])) for r in j['roads']),scores=[(int(r['ego_agent_idx']),int(ag[r['ego_agent_idx']].entity_id),float(r['interactivity_score']),float(r['lane_multiplier'])) for r in scores])
    tmp=out.with_suffix('.tmp')
    tmp.write_text(json.dumps(result,separators=(',',':')))
    tmp.replace(out)
def crossings(scenario,min_goal_dist,ego_idx):
    assert min_goal_dist==10.
    return lib.count(len(pts),ego_idx,pts.ctypes.data,valid.ctypes.data,okay.ctypes.data)
def ttc(scenario,ttc_threshold,ego_idx):
    k=ego_idx
    dx,dy=pts[:,:2].transpose(1,0,2)-pts[k,:2,None]
    dvx,dvy=pts[k,2:,None]-pts[:,2:].transpose(1,0,2)
    dist=np.sqrt(dx.astype('d')**2+dy.astype('d')**2)
    dot=dx*dvx+dy*dvy
    closing=np.divide(dot,dist,out=np.zeros_like(dist),where=dist>0)
    return int(((valid!=0)&(valid[k]!=0)&(dist<=50)&(closing>0.1)&(dist<ttc_threshold*closing)).any(0).sum())
def dynamics(scenario,min_goal_dist,ego_idx,dt=0.1):
    assert min_goal_dist==10.
    k=ego_idx
    ok=valid.astype(bool)&okay[:,None].astype(bool);ok[k]=False
    dx,dy=pts[:,:2].transpose(1,0,2)-pts[k,:2,None]
    d=np.sqrt(dx*dx+dy*dy)
    d[~ok]=np.inf
    dtc=d.min(0)[1:-1]
    dtc[~(valid[k,:-2]&valid[k,1:-1]&valid[k,2:]).astype(bool)]=np.inf
    w=1./np.maximum(dtc.astype('d'),1.)
    heading=scenario.entities[k].traj_heading
    accel=np.diff(np.sqrt(pts[k,2]**2+pts[k,3]**2))/dt
    h=np.diff(heading)
    steer=np.arctan2(np.sin(h),np.cos(h))
    return float(sum(w*np.abs(np.diff(accel)))),float(sum(w*np.abs(np.diff(steer))))
if __name__=='__main__':
    ex.compute_trajectory_crossings=crossings
    ex.compute_ttc_critical_steps=ttc
    ex.compute_proximity_weighted_ego_dynamics=dynamics
    start=time.monotonic()
    with mp.get_context('fork').Pool(int(sys.argv[1])) as pool:
        for n,_ in enumerate(pool.imap_unordered(scan,range(len(files)),chunksize=4),1):
            if n%200==0:print(n,round(time.monotonic()-start,2))
