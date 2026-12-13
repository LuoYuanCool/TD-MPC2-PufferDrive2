"""Freeze 256 additional WOMD records without any policy calls or outcome filtering."""
import csv
import ctypes as ct
import json
import math
import os
from pathlib import Path
import random

import numpy as np

ROOT = Path(__file__).resolve().parent
EXP = ROOT.parents[1]
PHYS = EXP / 'native_multiagent_phys_bptt_spowl'
INVENTORY = PHYS / 'stage4_5_phys_bptt_mechanism/cache'
PRIOR = ROOT.parent / 'C_v5/configs/independent_validation.json'
PPO = Path('/home/liangshuang/pufferdrive/experiments/ppo_continuous_baseline/evaluations/validation-manifest.json')
SEED = 7122026
COUNT = 256


def read(path):
    return json.loads(path.read_text())


class MapRow(ct.Structure):
    """Read-only target metadata from the existing native map_inventory.c ABI."""
    _fields_ = [('id', ct.c_char * 17), ('track', ct.c_int), ('count', ct.c_int),
                *[(k, ct.c_float) for k in ('distance', 'x', 'y', 'vx', 'vy', 'heading', 'gx', 'gy')],
                ('path_x', ct.c_float * 91), ('path_y', ct.c_float * 91), ('valid', ct.c_int * 91)]


def inspect(directory, mid):
    row = MapRow()
    rc = inspect.native(os.fsencode(directory / f'map_{mid:03d}.bin'), ct.byref(row))
    if rc not in (0, 1) or not row.id:
        raise ValueError(f'Unavailable map header: {directory}/{mid}')
    if rc == 0:
        return row.id.decode(), None, None
    valid = np.asarray(row.valid, bool)
    xy = np.column_stack((row.path_x, row.path_y))[valid]

    def quantize(values, scale):
        return np.rint(np.asarray(values) / scale).astype('<i8').tobytes()

    initial = quantize((row.x, row.y, row.vx, row.vy), .1) + quantize(
        (math.cos(row.heading), math.sin(row.heading)), .01)
    geometry = (initial, quantize(xy, .1), quantize((row.x, row.y, row.gx, row.gy), .1))
    return row.id.decode(), row.track, geometry


def freeze():
    destination = ROOT / 'configs/fresh_validation.json'
    if destination.exists():
        return read(destination)
    inspect.native = ct.CDLL(str(INVENTORY / 'map_inventory.so')).inspect_map
    inspect.native.argtypes = [ct.c_char_p, ct.POINTER(MapRow)]
    inspect.native.restype = ct.c_int
    cfg = read(EXP / 'native_multiagent_tdmpc2/configs/resolved.json')['tdmpc2']
    train = Path(cfg['drive_map_dir'])
    val = Path(cfg['drive_validation_dir'])
    train_ids, geometry = set(), (set(), set(), set())
    for i in range(10_000):
        sid, _, keys = inspect(train, i)
        train_ids.add(sid)
        if keys is not None:
            for index, key in zip(geometry, keys):
                index.add(key)

    def scene_ids(rows):
        return {r['scenario_id'] for r in rows}

    exclusions = {'native_training': train_ids,
                  'fixed': scene_ids(read(PHYS / 'stage6_hybrid_phys_mppi/configs/cohorts.json')['history']),
                  'ppo_validation': set(read(PPO)['scenarios'].values()),
                  'stage6_confirm': scene_ids(read(PHYS / 'stage6_hybrid_phys_mppi/confirm_512_manifest.json')['scenes']),
                  'C_v5_independent': scene_ids(read(PRIOR)['scenes']),
                  'C_v6_fresh': scene_ids(read(ROOT.parent / 'C_v6/configs/fresh_validation.json')['scenes'])}
    for name in ('stage5_mppi_and_critic_cal', 'stage7_critic_calibration'):
        data = read(PHYS / name / 'configs/cal_split.json')
        exclusions[name] = set().union(*(scene_ids(rows) for rows in data.values() if isinstance(rows, list)))
    known = set().union(*exclusions.values())
    # These records have already been screened for duplicate source IDs and native
    # target geometry within validation, including historical PPO and SPI-CED tests.
    source = INVENTORY / 'unused_validation_candidates.csv'
    with source.open(newline='') as f:
        candidates = list(csv.DictReader(f))
    if len(candidates) != 7458:
        raise ValueError('Unexpected prior inventory size')
    for key in ('scenario_id', 'source_record', 'map_id', 'initial_fingerprint',
                'route_fingerprint', 'endpoints_fingerprint'):
        if len({r[key] for r in candidates}) != len(candidates):
            raise ValueError(f'Duplicated historical candidate identifier {key}')
    random.Random(SEED).shuffle(candidates)
    selected, excluded_ids, excluded_geometry = [], 0, 0
    for record in candidates:
        if record['scenario_id'] in known:
            excluded_ids += 1
            continue
        mid = int(record['map_id'])
        sid, track, keys = inspect(val, mid)
        if sid != record['scenario_id'] or track != int(record['target_track_id']):
            raise ValueError(f'WOMD ID or target differs from frozen inventory on {mid}')
        if any(key in index for index, key in zip(geometry, keys)):
            excluded_geometry += 1
            continue
        if len(selected) < COUNT:
            selected.append(dict(map_id=mid, scenario_id=sid, target_track_id=track,
                                 source_record=record['source_record']))
    ids = scene_ids(selected)
    if ids & known or len(ids) != len(selected):
        raise ValueError('Held-out scenario IDs contaminated')
    data = dict(available=len(selected) == COUNT, count=len(selected), seed=SEED, scenes=selected,
                map_ids=[r['map_id'] for r in selected], source=str(source),
                pre_screened_records=len(candidates), excluded_prior_ids=excluded_ids,
                excluded_training_geometry=excluded_geometry,
                eligible_count=len(candidates) - excluded_ids - excluded_geometry,
                exclusions={k: dict(count=len(v), overlap_with_selected=len(ids & v)) for k, v in exclusions.items()},
                selection='Random shuffle before C_v7 training. First 256 eligible prescreened records. No score or return filtering.',
                geometry='Duplicate training target initial position/velocity (0.1), orientation vector (0.01), valid path (0.1 m), or ordered endpoints (0.1 m) excluded.',
                independence_scope='New relative to known training, validation and model-selection IDs. This pool was previously screened for target layout and starts outside 2 m. Different records may share an underlying drive log.')
    destination.parent.mkdir(exist_ok=True)
    with destination.open('x') as f:
        json.dump(data, f, indent=2)
        f.write('\n')
    return data


if __name__ == '__main__':
    manifest = freeze()
    print({k: v for k, v in manifest.items() if k not in ('map_ids', 'scenes')})
