"""Screen source IDs and rounded native geometry without re-hashing assets."""
import ctypes as ct
from concurrent.futures import ThreadPoolExecutor
import math
import os
import zipfile
from collections import Counter
import numpy as np
from study import *
sys.path.insert(0,str(OLD))
from pool_power import MapRow,BASEDIR,DATA
f=ct.CDLL(str(OLD/'cache/map_inventory.so')).inspect_map
f.argtypes=[ct.c_char_p,ct.POINTER(MapRow)];f.restype=ct.c_int

def inspect(row,split):
    mid=int(row['map_id']);s=MapRow()
    rc=f(os.fsencode(BASEDIR/split/f'map_{mid:03d}.bin'),ct.byref(s))
    if rc!=1 or s.id.decode()!=row['scenario_id']:raise ValueError((split,mid,s.id,rc))
    def key(v,scale):return tuple(np.rint(np.array(v)/scale).astype(np.int64))
    mask=np.asarray(s.valid,bool)
    xy=np.column_stack((s.path_x,s.path_y))[mask]
    return (key([s.x,s.y,s.vx,s.vy],.1)+key([math.cos(s.heading),math.sin(s.heading)],.01),np.rint(xy/.1).astype('<i8').tobytes(),key([s.x,s.y,s.gx,s.gy],.1))

def main():
    if (OUT/'confirm_512_manifest.json').exists():return
    pool=csvin(OLD/'cache/unused_validation_candidates.csv')
    assert len(pool)==read(OLD/'results/step4_6_power_and_pool_audit.json')['pool']['pool_used_for_planning']==7458
    fixedrows=read(PHYS/'SPOWL_10M/evaluations/actor_only/step-10000000.json')['scenarios']
    fixed={r['scenario_id']:r for r in fixedrows}
    order=read(PHYS.parent/'native_multiagent_spowl_ddr_v1_struct_enc_10m/configs/validation-map-ids.json')
    anchors=read(PHYS/'stage4_terminal_bootstrap/data/holdout/plan.json')['anchors']
    dev={r['scenario_id'] for r in anchors}
    assert len(dev)==144 and dev<=fixed.keys() and len(fixedrows)==256
    all_map={r['map_id']:{k:r[k] for k in ('map_id','scenario_id','target_track_id','start_goal_distance')} for r in fixedrows}
    hist=[all_map[i] for i in order]
    write(OUT/'configs/cohorts.json',dict(dev=[r for r in hist if r['scenario_id'] in dev],history=hist))
    used={}
    for pg in ['train_det','train_random','val_det','val_random']:
        ids={}
        for path in sorted((PRE/'data/onpolicy'/pg).glob('*.npz')):
            with np.load(path) as p:
                ids.update({str(s):int(i) for s,i in zip(p['scenario_id'],p['map_id'],strict=True)})
        used[pg]=ids
    auditids={r['scenario_id'] for path in (PRE/'data/terminal_branches').glob('*.json') for r in read(path)['rows']}
    assert len(auditids)==48 and auditids<=used['val_det'].keys()
    training={k:v for s in used.values() for k,v in s.items()}
    assert len(training)==1280
    known_ids=set(fixed)|set(training)
    cached_train=read(OLD/'cache/inventory_training.json')
    known_ids.update(r['scenario_id'] for r in cached_train)
    assert not any(r['scenario_id'] in dev for r in pool)
    # The published recruitment list already excludes every known Stage 1/4/4.5
    # ID, source record and rounded geometry. Extend all five criteria to Stage C.
    with zipfile.ZipFile(DATA/'training-parallel.zip') as z:
        recs=sorted(Path(i.filename).stem for i in z.infolist() if i.filename.endswith('.json'))
    sources={'training/'+recs[mid] for mid in training.values()}
    cal_records=[dict(scenario_id=k,map_id=v) for k,v in training.items()]
    with ThreadPoolExecutor(max_workers=6) as ex:
        raw=list(ex.map(lambda r:inspect(r,'training'),cal_records))
        excluded=[set(row[j] for row in raw) for j in range(3)]
        geometry=ex.map(lambda r:inspect(r,'validation'),pool)
        eligible=[];counts=Counter()
        for row,geom in zip(pool,geometry,strict=True):
            match=[row['scenario_id'] in known_ids,row['source_record'] in sources,*[g in ix for g,ix in zip(geom,excluded)]]
            for key,hit in zip(('id','source','initial','route','endpoints'),match):
                counts[key]+=int(hit)
            if not any(match):eligible.append(row)
    rng=np.random.default_rng(SEED)
    scenes=[]
    for j in rng.choice(len(eligible),512,replace=False):
        r=eligible[j].copy()
        for k in ('map_id','target_track_id'):r[k]=int(r[k])
        r['start_goal_distance']=float(r.pop('distance'));assert r['start_goal_distance']>=2
        scenes.append(r)
    for k in ('scenario_id','map_id','source_record','initial_fingerprint','route_fingerprint','endpoints_fingerprint'):
        assert len({r[k] for r in scenes})==512
    write(OUT/'configs/design.json',dict(seed=SEED,bootstrap=20000,gamma_cost=.997,cost_limit=.2987392118022703,actor_updates=0,critic_updates=0,selection='Equal weight over both horizons 3/5 and P0/P1 on dev only. Eligible: positive safe success gain; arrival and mean speed at least A; no increase in mean collision, offroad or episode cost. Order ties by larger safe success, fewer collisions, fewer offroad, less episode cost, then D/B/C/D_pure. Otherwise confirm prespecified D.',h8='For each of 5 common dev arms compare 8 versus 5. Promote H8 if paired 95% lower bound for safe success > 0 and arrival/speed point estimates do not decline. Exploratory, report all five contrasts.',telemetry='All valid alive candidates and six iterations for means, longest uninterrupted run per candidate including zero, cumulative cost includes alive mask. Percentiles over a fixed stratified sample of candidates per iteration; details in tables.'))
    write(OUT/'confirm_512_manifest.json',dict(seed=SEED,pool_size=7458,eligible_after_stage_C=len(eligible),rejected_by_reason_including_overlaps=dict(counts),known_stage_C_groups={k:len(v) for k,v in used.items()},audit_subset=48,development_history_overlap=144,source='stage4_5_phys_bptt_mechanism/cache/unused_validation_candidates.csv; additional raw initial geometry/route/endpoints comparison against Stage C',scope='Record-level independence; underlying WOMD drive-log identifier unavailable.',scenes=scenes))
    print('frozen',len(eligible),'eligible, 512 selected',counts,flush=True)
if __name__=='__main__':main()

