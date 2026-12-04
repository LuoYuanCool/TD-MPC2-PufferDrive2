"""Freeze map identities and splits before collection or fitting."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import numpy as np

from archive61 import OUT, read, write

PHYS = OUT.parent
sys.path.insert(0, str(PHYS / 'stage4_5_phys_bptt_mechanism'))
from pool_power import BASEDIR, CACHE, inspect_one, provenance, static_reader

IDENTITY_FIELDS = ('scenario_id', 'source_record', 'initial_fingerprint',
                   'route_fingerprint', 'endpoints_fingerprint')
SEED = 20261204


def freeze():
    dest = OUT / 'configs/cal_split.json'
    if dest.exists():
        return read(dest)
    val = read(CACHE / 'inventory_validation.json')
    val_ids = {r['scenario_id'] for r in val}
    fixed = read(PHYS / 'stage6_hybrid_phys_mppi/configs/cohorts.json')
    confirm = read(PHYS / 'stage6_hybrid_phys_mppi/confirm_512_manifest.json')['scenes']
    assert len(fixed['dev']) == 144 and len(fixed['history']) == 256 and len(confirm) == 512
    assert {r['scenario_id'] for rows in (*fixed.values(), confirm) for r in rows} <= val_ids
    blocked = {k: {r[k] for r in val if k in r} for k in IDENTITY_FIELDS}
    used = {k: set() for k in IDENTITY_FIELDS}

    mapping = provenance('training', None)
    bins = {int(p.stem.split('_')[1]) for p in (BASEDIR / 'training').glob('map_*.bin')}
    assert bins == set(mapping) and len(bins) == 10_000
    order = np.random.default_rng(SEED).permutation(sorted(bins)).tolist()
    inspect = static_reader()
    chosen, excluded = [], Counter()
    print(f'Training source identities checked for {len(mapping)} maps. Screening against {len(val)} validation records.', flush=True)
    with ThreadPoolExecutor(max_workers=8) as executor:
        for start in range(0, len(order), 128):
            ids = order[start:start+128]
            for row in executor.map(lambda i: inspect_one(inspect, 'training', i, mapping[i]), ids):
                if not row['has_target']:
                    excluded['no_target'] += 1
                    continue
                match = next((k for k in IDENTITY_FIELDS if row[k] in blocked[k] or row[k] in used[k]), None)
                if match is not None:
                    excluded[match] += 1
                    continue
                for k in IDENTITY_FIELDS:
                    used[k].add(row[k])
                chosen.append(row)
                if len(chosen) == 3000:
                    break
            if len(chosen) == 3000:
                break
    if len(chosen) < 3000:
        write(OUT / 'results/split_blocked.json', {'eligible': len(chosen), 'rejections': excluded})
        raise RuntimeError(f'Only {len(chosen)} independent maps passed the required screening')
    plan = dict(cal_train=chosen[:2100], cal_val=chosen[2100:2550], cal_audit=chosen[2550:])
    for k in IDENTITY_FIELDS:
        assert len({r[k] for r in chosen}) == len(chosen)
        assert not used[k] & blocked[k]
    plan['protocol'] = dict(seed=SEED, unit='individual WOMD map record with unique scene, source and rounded geometry',
                            isolation_fields=IDENTITY_FIELDS, disjoint_from_full_validation_maps=len(val),
                            exclusions=excluded, original_model_exposure='Maps come from the original WOMD training pool.',
                            grouping_limit='Processed records provide per-map source IDs, not the underlying WOMD drive-log IDs.')
    write(dest, plan)
    print('Frozen map split 2100/450/450, zero overlaps on all five keys.', flush=True)
    return plan


if __name__ == '__main__':
    freeze()
