"""Pilot17 evaluation rosters. No inference, training labels or checkpoint access."""
import csv
import hashlib
import json
import math
from pathlib import Path
import struct

import numpy as np

ROOT = Path(__file__).resolve().parent
V = ROOT.parent
MAN = V / 'manifests'
OLD = V / 'pilot_10_retention'
DIAG = V / 'pilot_10_diagnosis'
OUT = ROOT / 'eval'
SIZES = dict(dev=768, test=736, holdout=2048, replication=3072, unseen=2048)
SEED = 17001


def read(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def write(p, rows):
    tmp = p.with_suffix('.tmp')
    with tmp.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(p)


def key(r):
    return int(r['map_id']), r['scenario_id'], int(r['track_id'])


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def directory(split):
    meta = 'train' if split in ('dev', 'train') else 'fixed'
    return json.loads((MAN / f'{meta}.json').read_text())['map_dir']


def initial(folder, mid):
    # Same layout as pilot_10_diagnosis/train_counts.py. Only the SDC's
    # initial frame and the static goal enter these reporting strata.
    with (folder / f'map_{mid:03d}.bin').open('rb') as f:
        scenario, index, n = struct.unpack('<16sii', f.read(24))
        f.seek(n*4 + 8, 1)
        for j in range(index+1):
            _, kind, tid, k = struct.unpack('<4i', f.read(16))
            if j < index:
                f.seek(32*k + 28, 1)
        assert kind == 1 and k == 91
        data = f.read(k*32)
        x, y, _, vx, vy, _, yaw = np.frombuffer(data, dtype='<f4', count=7*k)[::k].astype(float)
        valid = struct.unpack_from('<i', data, 28*k)[0]
        assert valid
        _, _, _, gx, gy, _, _ = struct.unpack('<6fi', f.read(28))
    bearing = math.remainder(math.atan2(gy-y, gx-x)-yaw, 2*math.pi)
    return dict(map_id=mid, scenario_id=scenario.rstrip(b'\0').decode(), track_id=tid,
                initial_distance=math.hypot(gx-x, gy-y), bearing_deg=math.degrees(bearing),
                v0=math.hypot(vx, vy))


def hard_groups(train):
    # Each failed map has two pre-intervention checks for each historical I.
    by_map = {int(r['map_id']): r for r in train}
    counts = {}
    for r in read(DIAG / 'query.csv'):
        mid, seed = int(r['map_id']), int(r['seed'])
        tag = seed, (int(r['stage'])-1)//3
        q = counts.setdefault(mid, {})
        assert tag not in q and int(by_map[mid]['base']) != 0
        q[tag] = int(r['before']) == 0, int(r['selected']) > 0
    final = {(int(r['map_id']), int(r['seed'])): int(r['outcome']) for r in read(DIAG / 'final_train.csv')}
    result = []
    seeds = (909, 910, 911)
    for mid, r in by_map.items():
        if float(r['initial_distance']) >= 30 or abs(float(r['bearing_deg'])) < 25:
            continue
        q = counts.get(mid, {})
        if int(r['base']) != 0:
            assert set(q) == {(s, j) for s in seeds for j in (0, 1)}
        wins = sum(a for a, _ in q.values())
        picks = sum(b for _, b in q.values())
        result.append(dict(**r, wins=wins, picks=picks,
                           hard129=int(picks > 0 and wins == 0), hard52=int(picks == 6),
                           **{f'I{s}': final[mid, s] for s in seeds}))
    assert len(result) == 742
    for n, n_any, successes in ((129, 7, 13), (52, 2, 5)):
        solved = [sum(r[f'I{s}'] == 0 for s in seeds) for r in result if r[f'hard{n}']]
        assert (len(solved), sum(x > 0 for x in solved), sum(solved)) == (n, n_any, successes)
    return result


def main():
    folder = OUT / 'rosters'
    folder.mkdir(exist_ok=True, parents=True)
    def manifest(c):
        return [r for r in read(MAN / f'{c}.csv')
                if r['is_sdc'] == 'True' and r['starts_inside_goal_radius'] == 'False']
    tr = {int(r['map_id']): r for r in manifest('train')}
    # Reconstruct the original Pilot08 split exactly as collect17 does.
    order = np.random.default_rng(808).permutation(sorted(tr))
    dev = [tr[int(mid)] for mid in order[:768]]
    training = read(DIAG / 'training.csv')
    assert len(training) == 7953 and all(key(tr[int(r['map_id'])]) == key(r) for r in training)
    assert sorted(int(r['map_id']) for r in training + dev) == sorted(tr)
    hard = hard_groups(training)
    write(folder / 'near_train.csv', hard)
    names = ('fixed', 'independent', 'fresh')
    rosters = dict(dev=dev, test=[r for c in names for r in manifest(c)],
                   holdout=read(OLD / 'holdout/ids.csv'), replication=read(OLD / 'replication/ids.csv'))
    prior = [json.loads((MAN / f'{s}.json').read_text()) for s in names]
    skip = {i for d in prior for i in d['map_ids']}
    seen = {r['scenario_id'] for d in prior + [json.loads((MAN / 'train.json').read_text())]
            for r in d['scenes']}
    for r in rosters['holdout'] + rosters['replication']:
        skip.add(int(r['map_id']))
        seen.add(r['scenario_id'])
    candidates = sorted(set(range(10000)) - skip)
    directory_val = Path(directory('unseen'))
    rng = np.random.default_rng(SEED)
    fresh = []
    inside = duplicate = 0
    for mid in rng.permutation(candidates):
        r = initial(directory_val, int(mid))
        if r['scenario_id'] in seen:
            duplicate += 1
        elif r['initial_distance'] < 2:
            inside += 1
        else:
            seen.add(r['scenario_id'])
            fresh.append(r)
        if len(fresh) == SIZES['unseen']:
            break
    rosters['unseen'] = fresh
    out = dict(seed=SEED, candidates=len(candidates), inside=inside, duplicate=duplicate, sha256={})
    ids = set()
    for name, rows in rosters.items():
        maps = Path(directory(name))
        raw = rows if name == 'unseen' else [initial(maps, int(r['map_id'])) for r in rows]
        assert len(rows) == len({int(r['map_id']) for r in rows}) == SIZES[name]
        for a, b in zip(raw, rows, strict=True):
            assert key(a) == key(b) and abs(a['initial_distance']-float(b['initial_distance'])) < .001
            assert a['scenario_id'] not in ids
            ids.add(a['scenario_id'])
        path = folder / f'{name}.csv'
        if path.exists():
            assert list(map(key, read(path))) == list(map(key, raw)), 'Evaluation roster changed'
        write(path, raw)
        out['sha256'][name] = digest(path)
    print(out, flush=True)
    (folder / 'manifest.json').write_text(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
