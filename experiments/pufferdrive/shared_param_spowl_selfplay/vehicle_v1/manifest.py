"""Freeze vehicle-only cohorts from the same native map allocator as the DDR bridge.
Run from vehicle_v1/ with ./cpu.sh manifest.py. Existing manifests must match.
"""
import csv
import ctypes as ct
import io
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SHARED = HERE.parent
OUT = HERE/'manifests'
M4 = SHARED/'C_v12/analysis/cpu_m4/full_speed'
BINS = Path('/home/liangshuang/pufferdrive/PufferDrive/resources/drive/binaries')
COHORTS = ('fixed', 'independent', 'fresh')


def freeze(name, data):
    OUT.mkdir(exist_ok=True)
    dst = OUT/name
    if dst.exists():
        if dst.read_text() != data:
            raise RuntimeError(f'Frozen {dst} differs. Kept original.')
        return
    tmp = OUT/f'.{name}.{os.getpid()}.tmp'
    tmp.write_text(data)
    os.link(tmp, dst)
    tmp.unlink()


def freeze_json(name, content):
    freeze(name+'.json', json.dumps(content, ensure_ascii=False, allow_nan=False, indent=2)+'\n')


def freeze_csv(name, rows):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    freeze(name+'.csv', buf.getvalue())


def inventory(cohort):
    path = M4/('inventory_'+('training_pool' if cohort=='train' else cohort)+'.csv')
    with path.open() as f:
        yield from csv.DictReader(f)


def map_sources(cohort):
    if cohort=='train':
        return list(range(10000)), {}
    if cohort=='fixed':
        from common_sp import VAL_MAP_IDS_PATH
        return json.loads(VAL_MAP_IDS_PATH.read_text()), {}
    src = {'independent': 'C_v5/configs/independent_validation.json',
           'fresh': 'C_v7/configs/fresh_validation.json'}[cohort]
    orig = json.loads((SHARED/src).read_text())
    return orig['map_ids'], {s['map_id']: (s['scenario_id'], int(s['target_track_id'])) for s in orig['scenes']}


def velocity_report(values):
    result = {}
    for mode, samples in zip(('initial', 'reentry', 'continuous'), values):
        row = dict(n=int(samples[0]), nonfinite_source=int(samples[1]), zero_xyz_source=int(samples[2]))
        if mode=='continuous':
            row.update(mean_xy_error_mps=samples[3]/max(samples[0]-samples[1], 1), max_xy_error_mps=samples[4],
                       xy_error_over_1e_3=int(samples[5]), xy_error_over_1=int(samples[6]),
                       z_error_over_1e_3=int(samples[7]), zero_xy_but_moving=int(samples[8]),
                       backward_speed_between_1e_3_and_1=int(samples[9]))
        else:
            row['unknown_causal_velocity'] = row['n']
        result[mode] = row
    return result


def scan(cohort, scan_fn, cfg, cap, active_count):
    ids, expected = map_sources(cohort)
    assert len(ids)==len(set(ids))==(10000 if cohort=='train' else 256)
    folder = BINS/('training' if cohort=='train' else 'validation')
    init, dt, radius = cfg['init_steps'], cfg['dt'], cfg['goal_radius']
    meta = np.zeros(8, dtype=np.int32)
    slots = np.zeros((cap,10), dtype=np.int32)
    distances = np.zeros(cap, dtype=np.float32)
    velocity = np.zeros((3,10), dtype=np.float64)
    stats = Counter()
    scenes, rows, issues, gaps = [], [], [], []
    old, new = {}, {}
    m4 = {}
    for record in inventory(cohort):
        sid, tid = record['scenario_id'], int(record['track_id'])
        mid = int(record['map_id'])
        m4[mid] = sid
        if record['role']=='1' and record['ego_type']=='1':
            assert (sid,tid) not in old
            old[(sid,tid)] = mid, int(record['entity_index']), int(record['slot'])
    for mid in ids:
        target = folder/f'map_{mid:03d}.bin'
        if not target.is_file():
            issues.append(dict(map_id=mid, error='missing binary', path=str(target)))
            continue
        with target.open('rb') as f:
            sid = f.read(16).rstrip(b'\0').decode('ascii')
        def error(message, **other):
            issues.append(dict(map_id=mid, scenario_id=sid, error=message, **other))
        if sid!=m4.get(mid):
            error('M4 map mismatch', expected=m4.get(mid))
        meta.fill(-1)
        n = scan_fn(os.fsencode(target), cap, init, meta.ctypes.data, slots.ctypes.data,
                    distances.ctypes.data, dt, velocity.ctypes.data)
        sdc, n_objects, a, r, idx, tid, typ, valid = meta.tolist()
        if n < 0:
            error('native map or SDC', rc=n, sdc=sdc, num_objects=n_objects,
                  entity=idx, track_id=tid, type=typ, init_valid=valid)
            continue
        counted = active_count(str(folder), mid)
        if not (0<a<=n<=cap and a==counted):
            error('active count', active=a, admitted=n, prescan=counted, tracks=slots[:n,1].tolist())
            continue
        if sdc>=0 and slots[0,0]!=sdc:
            error('SDC is not designated vehicle', entity=sdc, track_id=int(slots[0,1]))
        if r!=slots[:n,5].sum():
            error('replay count mismatch', count=r, actual=int(slots[:n,5].sum()))
        if len(set(slots[:n,1]))!=n:
            error('duplicate tracks', tracks=slots[:n,1].tolist())
        t0 = int(slots[0,1])
        if expected and expected.get(mid)!=(sid,t0):
            error('target identity changed', track_id=t0, expected=expected.get(mid))
        stats['with_sdc'] += int(sdc>=0)
        stats['admitted'] += n
        stats['map_with_reentry'] += int(any(slots[s,7] for s in range(a,n) if slots[s,5]))
        for slot in range(n):
            idx, tid, typ, valid, active, replay, expert, reentries, first_return, pairs = slots[slot].tolist()
            if (valid!=1 or active!=int(slot<a) or (slot<a and (typ!=1 or replay)) or
                    (slot>=a and replay!=int(typ in (1,2,3)))):
                error('incorrect native slot', slot=slot, entity=idx, track_id=tid, type=typ,
                      active=active, valid=valid, replay=replay, expert=expert)
            if slot>=a:
                if replay:
                    stats['replay_'+{1:'vehicle', 2:'pedestrian', 3:'cyclist'}.get(typ,'unknown')] += 1
                    if reentries:
                        stats['reentering_tracks'] += 1
                        gaps.append(dict(map_id=mid, scenario_id=sid, track_id=tid, entity_index=idx,
                                         type_id=typ, first_return=first_return, reentries=reentries))
                else:
                    stats['background_static'] += 1
                continue
            d = float(distances[slot])
            if not np.isfinite(d):
                error('invalid goal distance', track_id=tid, distance=str(d))
            rows.append(dict(map_id=mid, scenario_id=sid, track_id=tid, slot=slot, entity_index=idx,
                             initial_distance=d, is_target=slot==0, starts_inside_goal_radius=d<radius,
                             is_sdc=idx==sdc, is_long=d>=100., type_id=typ))
            new[(sid,tid)] = mid, idx, slot
        scenes.append(dict(map_id=mid, scenario_id=sid, target_track_id=t0,
                           track_ids=slots[:a,1].tolist(), sdc_index=sdc))
    changes = [dict(scenario_id=s, track_id=t, old=old.get((s,t)), new=new.get((s,t)))
               for s,t in sorted(new.keys() ^ old.keys())]
    for k in new.keys() & old.keys():
        if old[k][:2]!=new[k][:2]:
            issues.append(dict(error='same key assigned to different entity', key=k, old=old[k], new=new[k]))
    if changes or issues:
        print(json.dumps(dict(cohort=cohort, issues=issues, changes=changes), ensure_ascii=False))
        raise RuntimeError('Census anomaly. Original cohort retained, no substitutions.')
    stats.update(n_maps=len(scenes), n_vehicles=len(rows), n_target=sum(r['is_target'] for r in rows),
                 n_outside=sum(not r['starts_inside_goal_radius'] for r in rows),
                 n_target_outside=sum(r['is_target'] and not r['starts_inside_goal_radius'] for r in rows),
                 n_long=sum(r['is_long'] for r in rows), n_old_motor=len(old), n_added=0, n_removed=0,
                 n_slot_reordered=sum(old[k][2]!=new[k][2] for k in old))
    print(cohort, dict(stats), flush=True)
    return dict(cohort=cohort, map_dir=str(folder), map_ids=ids, scenes=scenes, summary=dict(stats),
                velocity=velocity_report(velocity), identity_changes=changes), rows, gaps


def raw_xy_issues():
    # Retain the exact IDs/ticks behind any large discrepancy, from map records
    # before recentering. Native checks above run on the actual centered data.
    import struct
    cfg = json.loads((OUT/'census.json').read_text())
    issues=[]
    dt = np.float32(cfg['dt'])
    for name in (*COHORTS, 'train'):
        obj = json.loads((OUT/f'{name}.json').read_text())
        raw = Path(obj['map_dir'])
        start = len(issues)
        for scene in obj['scenes']:
            mid = scene['map_id']
            with (raw/f'map_{mid:03d}.bin').open('rb') as f:
                sid, sdc, count = struct.unpack('<16sii',f.read(24))
                assert sid.rstrip(b'\0').decode('ascii') == scene['scenario_id']
                f.seek(4*count, 1)
                num, _ = struct.unpack('<ii', f.read(8))
                cap = cfg['cap']
                admitted = int(sdc>=0)
                for i in range(num):
                    if admitted>=cap:
                        break
                    _, typ, tid, n = struct.unpack('<iiii',f.read(16))
                    assert typ in (1,2,3)
                    buf = f.read(32*n+28)
                    if i==sdc or struct.unpack_from('<i',buf,n*28)[0]!=1:
                        continue
                    admitted += 1
                    if tid in scene['track_ids']:
                        continue
                    valid = np.frombuffer(buf,dtype='<i4',offset=n*28,count=n)
                    x,y,_,vx,vy = np.frombuffer(buf,dtype='<f4',count=n*5).reshape(5,n)
                    dx = np.diff(x)/dt
                    dy = np.diff(y)/dt
                    err = np.hypot(dx-vx[1:],dy-vy[1:])
                    for t in np.flatnonzero(valid[:-1]&valid[1:]&(err>1.e-3))+1:
                        issues.append(dict(cohort=name, map_id=mid, scenario_id=scene['scenario_id'],
                             entity_index=i, track_id=tid, type_id=typ, tick=t,
                             x_prev=x[t-1], y_prev=y[t-1], x=x[t], y=y[t],
                             vx=vx[t], vy=vy[t], dx_dt=dx[t-1], dy_dt=dy[t-1], error_mps=err[t-1]))
        assert len(issues)-start==obj['velocity']['continuous']['xy_error_over_1e_3'],name
    if issues:
        freeze_csv('velocity_xy_exceptions', issues)


def main():
    from env import bridge, native, active_count
    lib = bridge()[0]
    print('vehicle_scan from', lib._name, flush=True)
    scan_fn = lib.vehicle_scan
    scan_fn.argtypes = [ct.c_char_p,ct.c_int,ct.c_int,ct.c_void_p,ct.c_void_p,
                        ct.c_void_p,ct.c_float,ct.c_void_p]
    scan_fn.restype = ct.c_int
    cfg = native.NATIVE_CONFIG['env']
    combined, all_ids = {}, set()
    for cohort in (*COHORTS, 'train'):
        obj, rows, gaps = scan(cohort, scan_fn, cfg, native.CAP, active_count)
        scene_ids = [r['scenario_id'] for r in obj['scenes']]
        overlap = all_ids.intersection(scene_ids)
        if overlap or len(set(scene_ids))!=len(scene_ids):
            raise RuntimeError(f'Duplicate scenario_ids for {cohort}: {overlap}')
        all_ids.update(scene_ids)
        combined[cohort] = obj, rows, gaps
    for name,(obj,rows,gaps) in combined.items():
        freeze_json(name, obj)
        freeze_csv(name, rows)
        if gaps:
            freeze_csv(name+'_reentry', gaps)
    freeze_json('census', dict(scenario_ids_disjoint=True, n_scenarios=len(all_ids), cap=native.CAP,
              dt=cfg['dt'], init_steps=cfg['init_steps'], goal_radius=cfg['goal_radius'],
              control_mode='control_vehicles', init_mode='create_all_valid',
              velocity_note='Counts over valid registered background trajectory frames. For continuous pairs errors compare velocity fields to adjacent backward differences. Initial and gap recovery frames are causally unknown.',
              cohorts={c:{'summary':d['summary'], 'velocity':d['velocity']} for c,(d,_,_) in combined.items()}))


if __name__=='__main__':
    import sys
    if sys.argv[1:]!=['--velocity-only']:
        main()
    raw_xy_issues()
