"""CPU only. Initial SDC geometry for the 768 training-pool WOMD dev runs.

start_speed, v_forward, v_left in m/s, start_yaw in world radians.
front15/30: admitted vehicle center 0 < x <= 15/30 m and |y| <= 2 m in ego frame.
cross_edge: the straight start-goal segment crosses a ROAD_EDGE in 2D.
Both flags describe geometry only. Neither establishes an actual conflict or route.
"""
import csv
import json
from pathlib import Path
import struct
import numpy as np

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / 'runs'
KEYS = ('map_id', 'scenario_id', 'track_id', 'bearing_deg', 'initial_distance')


def crosses(edges, start, goal):
    if not edges:
        return False
    axis = goal - start
    length = np.linalg.norm(axis)
    u = axis / length
    segments = np.concatenate(edges) - start
    x = segments @ u
    y = segments @ np.array([-u[1], u[0]])
    keep = y[:, 0] * y[:, 1] < 0
    at = x[keep, 0] - y[keep, 0] * np.diff(x[keep], axis=1)[:, 0] / np.diff(y[keep], axis=1)[:, 0]
    return ((at > 0) & (at < length)).any()


def geometry(folder, row):
    vehicles, edges = [], []
    admitted = 1  # WOMD set_active_agents admits the SDC first, then up to 31 valid objects.
    with (folder / f"map_{int(row['map_id']):03d}.bin").open('rb') as fp:
        name, sdc, n = struct.unpack('<16sii', fp.read(24))
        assert name.rstrip(b'\0').decode() == row['scenario_id']
        fp.seek(4*n, 1)
        count, roads = struct.unpack('<ii', fp.read(8))
        for j in range(count + roads):
            _, typ, track, n = struct.unpack('<4i', fp.read(16))
            if j < count:
                frame = np.frombuffer(fp.read(28*n), '<f4').reshape(7, n)[:, 0]
                valid = np.frombuffer(fp.read(4*n), '<i4')[0]
                _, _, _, gx, gy, _, _ = struct.unpack('<6fi', fp.read(28))
                if j == sdc:
                    assert valid and typ == 1 and track == int(row['track_id'])
                    start, goal = frame[:2].astype(float), np.array([gx, gy])
                    velocity, yaw = frame[3:5], float(frame[6])
                elif valid and admitted < 32:
                    admitted += 1
                    if typ == 1:
                        vehicles.append(frame[:2])
            else:
                if typ == 6 and n > 1:  # ROAD_EDGE
                    xy = np.frombuffer(fp.read(12*n), '<f4').reshape(3, n)[:2].T
                    edges.append(np.stack([xy[:-1], xy[1:]], axis=1))
                else:
                    fp.seek(12*n, 1)
                fp.seek(28, 1)
    assert abs(np.linalg.norm(goal - start) - float(row['initial_distance'])) < 1e-3
    c, s = np.cos(yaw), np.sin(yaw)
    rotate = np.array([[c, -s], [s, c]])
    vx, vy = velocity @ rotate
    x, y = ((np.asarray(vehicles).reshape(-1, 2) - start) @ rotate).T
    front = (x > 0) & (np.abs(y) <= 2)
    return dict({k: row[k] for k in KEYS}, start_speed=np.linalg.norm(velocity), start_yaw=yaw,
                v_forward=vx, v_left=vy, front15=int((front & (x <= 15)).any()),
                front30=int((front & (x <= 30)).any()), cross_edge=int(crosses(edges, start, goal)))


def summarize(rows):
    # Same-seed paired checkpoints. Count scenes separately from evaluation events.
    outcomes, steps = [], []
    for tag in ('A200', 'A250', 'A300', 'B250', 'C250', 'C300'):
        with (RUNS / f's1/{tag[0]}/eval/{tag[1:]}000/dev.csv').open() as f:
            batch = list(csv.DictReader(f))
        assert len(batch) == len(rows) and all(r[k] == b[k] for r, b in zip(rows, batch) for k in KEYS)
        outcomes.append([int(b['outcome']) for b in batch])
        steps.append([int(b['steps']) for b in batch])
    y, ticks = np.array(outcomes).T, np.array(steps).T
    first = ((y == 2) & (ticks == 1)).all(1)
    print('Off-road at step 1 in all six, retained:', [rows[i]['map_id'] for i in np.flatnonzero(first)])
    large = np.abs([float(r['bearing_deg']) for r in rows]) >= 25
    d = np.array([float(r['initial_distance']) for r in rows])
    mid = (d >= 10) & (d < 60)
    print('subset, n, always failed, mixed, always collided, safe/collision/offroad/timeout events')
    flags = {k: np.array([bool(r[k]) for r in rows]) for k in ('front15', 'front30', 'cross_edge')}
    flags['speed<1'] = np.array([r['start_speed'] < 1 for r in rows])
    flags['distance>=100'] = d >= 100
    for field, subset in [('speed<1', ~large & mid), ('front15', ~large & mid),
                          ('front30', large & mid), ('cross_edge', large & mid), ('distance>=100', ~large)]:
        for state in (True, False):
            part = y[subset & (flags[field] == state)]
            fails = (part != 0).sum(1)
            print(field, state, len(part), (fails == 6).sum(), ((fails > 0) & (fails < 6)).sum(),
                  (part == 1).all(1).sum(), np.bincount(part.ravel(), minlength=4))


if __name__ == '__main__':
    folder = Path(json.loads((ROOT.parent / 'manifests/train.json').read_text())['map_dir'])
    with (RUNS / 's1/A/eval/200000/dev.csv').open() as f:
        rows = [geometry(folder, r) for r in csv.DictReader(f)]
    assert len(rows) == len({r['scenario_id'] for r in rows}) == 768
    out = RUNS / 'scene_study/geometry.csv'
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(out, len(rows), {k: sum(r[k] for r in rows) for k in ('front15', 'front30', 'cross_edge')})
    summarize(rows)
