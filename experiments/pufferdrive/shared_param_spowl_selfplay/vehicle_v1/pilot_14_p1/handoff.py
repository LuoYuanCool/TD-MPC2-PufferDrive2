"""P1 WOMD diagnostic, post-selected reference tapes only. No fitting or parameter updates."""
import argparse
import csv
import json
from time import monotonic
import numpy as np
from frozen import ROOT, OUT, V, get_model, reference, policy, environment, scenarios

INPUT = ROOT / 'inputs'
MODELS = 'P350 I909 I910 I911 D300 C275 C300'.split()
FIELDS = ('x y heading speed_signed bearing_deg goal_distance time_left edge_m '
          'post_x post_y post_heading post_speed accel_mps2 steer_rad post_distance '
          'ttc_s lead_gap_m road lane_alignment post_event').split()


def read(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def save(name, rows, **arrays):
    if arrays:
        np.savez_compressed(dest / (name + '.npz'), **arrays, features=np.array(FIELDS))
    with (dest / (name + '.csv')).open('w', newline='') as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def edge_distance(x):
    # Native Classic observation, 8 ego + 31*7 peers + 128*7 road. Visible edge
    # segments only. Distance from centre, not clearance of the oriented vehicle.
    road = x[:, 225:1121].reshape(len(x), 128, 7)
    i, j = np.nonzero(road[:, :, 6] == 2)  # ROAD_EDGE - 4
    s = road[i, j]
    mid, axis, half = s[:, :2]*50, s[:, 4:6], s[:, 2]*100
    along = (mid*axis).sum(1).clip(-half, half)
    dist = np.full(len(x), np.inf)
    np.minimum.at(dist, i, np.linalg.norm(mid - along[:, None]*axis, axis=1))
    return np.where(np.isfinite(dist), dist, np.nan)


def run(rows, tape, lengths, ag=None, *, record=False, expected=None, timing=False):
    """Open [0,length) loop for a tape, or change only steering on [start,start+duration)."""
    n = len(rows)
    acts = np.zeros((n, 90, 2), np.float32)
    trace = np.full((n, 90, len(FIELDS)), np.nan, np.float32)
    obs = np.zeros((n, 90, 1126), np.float32) if record else None
    end, y = np.zeros(n, int), np.full(n, -1)
    if timing:
        start = np.array([r['start'] for r in rows])
    for b in range(0, n, args.batch):
        part = rows[b:b+args.batch]
        idx = np.arange(b, b+len(part))
        env = environment(part, directory)
        try:
            state = env.motion()
            for t in range(90):
                live = y[idx] < 0
                if not live.any():
                    break
                ii = idx[live]
                x = env.actor_observations()[live, 0]
                if record:
                    obs[ii, t] = x
                if expected is not None:
                    ref, seen, hist = expected
                    verify = (t <= lengths[ii]) & np.array([rows[i]['arm'] != 'Gmean' for i in ii])
                    # Same full observation incl. nearby traffic, clock, pose and all earlier commands.
                    jj = ii[verify]
                    assert np.array_equal(x[verify], seen[ref[jj], t])
                    assert np.array_equal(state[live][verify][:, [0, 1, 4]], hist[ref[jj], t, :3])
                if timing:
                    a = policy(ag, x)
                    take = (start[ii] <= t) & (t < lengths[ii])
                    a[take, 1] = tape[ii[take], 1]
                else:
                    a = tape[ii, t].copy()
                    free = t >= lengths[ii]
                    if free.any():
                        a[free] = policy(ag, x[free])
                assert np.isfinite(a).all() and np.abs(a).max() <= 1.
                acts[ii, t] = a
                action = np.zeros((len(part), env.cap, 2), np.float32)
                action[live, 0] = a
                out = env.step_all_agents(action, live)
                m, k = out['motion'], out['kinematics']
                hit = out['events'][:, 0]
                done = live & ((hit > 0) | out['terminated'][:, 0] | out['truncated'][:, 0])
                end[idx[done]] = t+1
                y[idx[done]] = np.where(hit[done] > 0, hit[done], np.where(out['reached'][done, 0], 0, 3))
                trace[ii, t] = np.column_stack((
                    state[live][:, [0, 1, 4]], x[:, 2]*100, np.degrees(np.arctan2(x[:, 1], x[:, 0])),
                    np.linalg.norm(x[:, :2], axis=1)*200, (90-t)*.1 + np.zeros(len(ii)), edge_distance(x),
                    m[live][:, [0, 1, 4]], k['speed_mps'][live, 0], k['accel_mps2'][live, 0],
                    out['steer_rad'][live], k['goal_distance_m'][live, 0], k['ttc_s'][live, 0],
                    k['lead_gap_m'][live, 0], env.components[live, 0, env.ix['road']],
                    k['lane_alignment'][live, 0], hit[live]))
                state = m
        finally:
            env.close()
    assert (y >= 0).all()
    for r, u, t in zip(rows, y, end):
        r.update(y=int(u), end=int(t))
    return acts, trace, obs


def prepare():
    c = [r for r in reference('C275') if abs(float(r['bearing_deg'])) >= 25
         and float(r['initial_distance']) < 100]
    ids = {int(r['map_id']): r for r in c}
    assert len(ids) == 160
    orig = {mid: np.zeros((90, 2), np.float32) for mid in ids}
    for row in read(INPUT / 'traceC275.csv'):
        mid = int(row['map_id'])
        if mid in ids:
            assert row['track_id'] == ids[mid]['track_id']
            orig[mid][int(row['t'])] = float(row['acc']), float(row['steer'])
    chosen = {mid: ('C275', -1, int(r['steps']), orig[mid]) for mid, r in ids.items()
              if r['outcome'] == '0'}
    locked, controls = [], []
    for kind in ('witness', 'var', 'offset', 'timing'):
        ref = read(INPUT / f'{kind}.csv')
        # var.csv has a separate appended one-step grid with no matching tapes.
        with (INPUT / f'{kind}.jsonl').open() as f:
            for i, line in enumerate(f):
                rec, r = json.loads(line), ref[i]
                mid = int(r['map_id'])
                if mid not in ids:
                    continue
                assert rec['map_id'] == mid and rec['track'] == int(r['track_id']) == int(ids[mid]['track_id'])
                a = np.asarray(rec['actions'], np.float32)
                if kind == 'timing':
                    h = rec['nfix']
                    if h not in (3, 10):
                        continue
                    assert np.array_equal(a[:h], orig[mid][:h])
                    locked.append(dict(map_id=mid, scenario_id=ids[mid]['scenario_id'], track_id=r['track_id'],
                                       h=h, idx=i, expected_y=int(r['y']), expected_end=int(r['steps']),
                                       original_y=int(ids[mid]['outcome']), original_end=int(ids[mid]['steps'])))
                    controls.append(a)
                elif r['y'] == '0':
                    chosen.setdefault(mid, (kind, i, int(r['steps']), a))
    assert len(chosen) == 159 and set(ids)-set(chosen) == {1550}
    selected = list(chosen)
    if args.smoke:
        selected = [next(m for m in chosen if chosen[m][0] == k)
                    for k in ('C275', 'witness', 'var', 'offset')]
    rows, tape = [], []
    for mid in selected:
        kind, i, length, a = chosen[mid]
        row = ids[mid]
        rows.append(dict(map_id=mid, scenario_id=row['scenario_id'], track_id=row['track_id'],
                         source=kind, idx=i, original_y=row['outcome'], original_end=row['steps'],
                         ref_end=length))
        tape.append(a)
    a, tr, x = run(rows, np.stack(tape), np.full(len(rows), 90), record=True)
    assert all(r['y'] == 0 and r['end'] == r['ref_end'] for r in rows)
    save('refs', rows, a=a, trajectory=tr)
    np.save(dest / 'check_observations.npy', x)
    if args.smoke:
        use = [i for i, r in enumerate(locked) if r['map_id'] in selected]
        locked, controls = [locked[i] for i in use], [controls[i] for i in use]
    acts, hist, _ = run(locked, np.stack(controls), np.full(len(locked), 90))
    for r in locked:
        assert (r['y'], r['end']) == (r['expected_y'], r['expected_end'])
        r['pre_done'] = int(r['end'] <= r['h'])
    save('locked', locked, a=acts, trajectory=hist)


def evaluate(name):
    refs = read(dest / 'refs.csv')
    with np.load(dest / 'refs.npz') as f:
        a, tr = f['a'], f['trajectory']
    seen = np.load(dest / 'check_observations.npy', mmap_mode='r')
    ag = get_model(name)
    rows, indices = [], []
    for i, r in enumerate(refs):
        for arm, lengths in [('G', [1, 3, 6, 10, 15]), ('Ghalf', [int(r['ref_end'])//2]),
                             ('Gmean', [3, 6, 10, 15])]:
            for h in lengths:
                rows.append(dict(model=name, map_id=r['map_id'], scenario_id=r['scenario_id'],
                                 track_id=r['track_id'], t=0, h=h, arm=arm, group='turn',
                                 source=r['source'], ref_end=int(r['ref_end'])))
                indices.append(i)
    indices = np.array(indices)
    lengths = np.array([r['h'] for r in rows])
    tape = a[indices]
    for j, r in enumerate(rows):
        if r['arm'] == 'Gmean':
            u = tape[j, :r['h']]
            u[:] = u.mean(0, dtype=float)
    acts, hist, _ = run(rows, tape, lengths, ag, expected=(indices, seen, tr))
    for j, r in enumerate(rows):
        h, e, i = r['h'], r['end'], indices[j]
        assert np.array_equal(acts[j, :min(h, e)], tape[j, :min(h, e)])
        r.update(pre_done=int(e <= h), full='', input_complete=int(e >= h),
                 acc_sum=float(acts[j, :h, 0].sum()), steer_sum=float(acts[j, :h, 1].sum()))
        if e >= h:
            np.testing.assert_allclose(acts[j, :h].sum(0, dtype=float), a[i, :h].sum(0, dtype=float), atol=2e-6)
    # The terminal flag is the first scored event only. value.py continues the process life.
    save(name, rows, a=acts, ref=a[indices], trajectory=hist)


def timing():
    cases = read(INPUT / 'steer.csv')
    table = {r['map_id']: r for r in read(V / 'manifests/train.csv') if r['is_sdc'] == 'True'}
    assert len(cases) == 122 and len(set(r['map_id'] for r in cases)) == 80
    assert not {r['map_id'] for r in cases} & {r['map_id'] for r in dev}
    all_rows, actions, traces = [], [], []
    for seed in ('909', '910', '911'):
        rows, targets = [], []
        chosen = [r for r in cases if r['seed'] == seed]
        for r in chosen[:3] if args.smoke else chosen:
            mid = r['map_id']
            entry, duration = int(r['t']), int(r['duration'])
            s = table[mid]
            assert abs(float(s['initial_distance'])-float(r['initial_distance'])) < .001
            for shift in (-3, 0, 3):
                if entry+shift < 0:
                    continue
                rows.append(dict(map_id=mid, scenario_id=s['scenario_id'], track_id=s['track_id'],
                                 seed=seed, t=entry, start=entry+shift, shift=shift, h=duration,
                                 free_y=int(r['steer_free']), target=float(r['target_steer'])))
                targets.append((0., float(r['target_steer'])))
        ends = np.array([r['start'] + r['h'] for r in rows])
        a, tr, _ = run(rows, np.array(targets, np.float32), ends, get_model('I'+seed), timing=True)
        for r in rows:
            r.update(pre_done=int(r['end'] <= r['start']),
                     executed=max(0, min(r['end']-r['start'], r['h'])))
        all_rows.extend(rows)
        actions.append(a)
        traces.append(tr)
    save('timing', all_rows, a=np.concatenate(actions), trajectory=np.concatenate(traces))
    print('timing original successes', sum(r['shift'] == 0 and r['y'] == 0 for r in all_rows))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['refs', 'timing', *MODELS])
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--batch', type=int, default=72)
    args = p.parse_args()
    directory, dev = scenarios('dev')
    dest = OUT / ('handoff_smoke' if args.smoke else 'handoff')
    dest.mkdir(parents=True, exist_ok=True)
    start = monotonic()
    if args.mode == 'refs':
        prepare()
    elif args.mode == 'timing':
        timing()
    else:
        evaluate(args.mode)
    print(args.mode, 'seconds', monotonic()-start, flush=True)
