"""Pilot 08. One frozen Actor against the same 768 WOMD scenes as Pilot 06."""
import argparse
import csv
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / 'pilot_06_risk'))
import eval06

# Reuse the read-only Pilot 05 SDC bridge, with cache and model paths in Pilot 08.
eval06.ROOT = ROOT


def evaluate(group, variant, step=370000):
    old = eval06.runtime()
    stem = 'step' if variant == 'raw' else 'inference-ema'
    path = ROOT / group / 'checkpoints' / f'{stem}-{step:08d}.pt'
    out = ROOT / group / 'eval' / str(step) / variant
    identity = dict(group=group, variant=variant, step=step, seed=old.EVAL_SEED,
                    weight_id=old.digest(path), manifests={
                        c: [old.digest(old.M / f'{c}.{s}') for s in ('csv', 'json')] for c in old.SETS})
    if (out / 'summary.json').exists():
        prev = json.loads((out / 'summary.json').read_text())
        assert prev['identity'] == identity and prev['csv_id'] == old.digest(out / 'vehicles.csv')
        print('cached', out, prev['outside'], flush=True)
        return

    agent, cfg, _ = eval06.load(path, group, variant, step)
    rows, cohorts = [], {}
    for c in old.SETS:
        batch, frames, _ = old.collect(agent, cfg, c)
        initial = frames['tick'] == 0
        assert frames['vehicle_idx'][initial].tolist() == list(range(256))
        for r, (x, y, _, _, yaw) in zip(batch, frames['pre'][initial], strict=True):
            delta = math.atan2(r['goal_y'] - y, r['goal_x'] - x) - yaw
            angle = math.degrees(math.atan2(math.sin(delta), math.cos(delta)))
            arrival = r['steps'] * old.DT
            r.update(mode='ego', label=f'{group}_{variant}', group=group, variant=variant, step=step,
                     angle_deg=abs(angle), signed_angle_deg=angle, outcome=r['out'],
                     arrival_s=arrival if r['success'] else None, safe_arrival_s=arrival if r['safe'] else None)
        rows.extend(batch)
        cohorts[c] = eval06.counts(batch)
        print(group, step, variant, c, cohorts[c], flush=True)

    outside = [r for r in rows if not r['starts_inside_goal_radius']]
    assert len(rows) == 768 and len(outside) == 736
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        table = Path(tmp) / 'vehicles.csv'
        with table.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        result = dict(identity=identity, csv_id=old.digest(table), all=eval06.counts(rows),
                      outside=eval06.counts(outside), by_cohort=cohorts)
        summary = Path(tmp) / 'summary.json'
        summary.write_text(json.dumps(result, indent=2) + '\n')
        table.replace(out / table.name)
        summary.replace(out / summary.name)
    print(group, step, variant, 'outside', result['outside'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('group', choices=list('ABCDE'))
    parser.add_argument('--variant', required=True, choices=('raw', 'ema'))
    parser.add_argument('--step', type=int, default=370000)
    evaluate(**vars(parser.parse_args()))
