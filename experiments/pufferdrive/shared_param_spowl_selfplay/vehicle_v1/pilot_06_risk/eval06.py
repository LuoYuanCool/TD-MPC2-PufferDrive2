"""Pilot 06. One 370K Actor per process, single SDC against frozen WOMD replay."""
import argparse
import csv
from dataclasses import replace
import json
import math
from pathlib import Path
import numpy as np
from unittest.mock import patch
import tempfile

ROOT = Path(__file__).resolve().parent
P05 = ROOT.parent / 'pilot_05_ego'
STEP = 370000


def runtime():
    # env05 installs the SDC-only bindings process-wide. Never activate local04 here.
    cache = ROOT / 'build/cache'
    import common_sp
    ensure = common_sp.ensure_cache_env
    def local_cache():
        common_sp.CACHE_DIR = cache
        return ensure()
    common_sp.ensure_cache_env = local_cache
    import build05
    bridge = P05 / 'build/native/ddr_bridge_all.so'
    assert bridge.is_file() and build05.ROOT == P05
    build05.compile_native = lambda: None
    import env05
    # The private loader uses a copy of cv6_env's globals, including the lock path.
    env05._private_bridge.__globals__.update(BUILD=cache, _compile=lambda: bridge)
    env05.cv6_env._compile = lambda: bridge
    import eval05
    eval05.enforce_strict_fp32(eval05.EVAL_SEED, label='pilot06/ego')
    return eval05


def load(path, group, variant, step):
    import torch
    from pilot_model import create_agent
    saved = torch.load(path, map_location='cpu', mmap=True, weights_only=False)
    assert (saved['group'], saved['variant'], saved['gradient_updates']) == (group, variant, step)
    agent, cfg, _ = create_agent(saved['native_layout'], 'D', seed=1, compile_flag=False)
    agent.cfg = cfg = replace(cfg, work_dir=str(ROOT), drive_output=str(ROOT))
    agent.load(saved)
    agent.scale.load_state_dict(saved['scale'])
    agent.model.eval()
    assert int(agent.model.actor_update_count) == step
    return agent, cfg, saved


def counts(rows):
    return dict(n=len(rows), **{k: sum(int(r[k]) for r in rows) for k in
                ('safe', 'incident', 'dnf', 'first_col', 'first_off', 'collision', 'offroad', 'timeout')})


def evaluate(group, variant):
    old = runtime()
    stem = 'step' if variant == 'raw' else 'inference-ema'
    source=P05 if group=='R0-LR' else ROOT
    step=350000 if group=='R0-LR' else STEP
    path = source / group / 'checkpoints' / f'{stem}-{step:08d}.pt'
    out = ROOT / group / 'eval' / variant
    info = dict(group=group, variant=variant, step=step, seed=old.EVAL_SEED, weight_id=old.digest(path),
                manifests={c: [old.digest(old.M / f'{c}.{s}') for s in ('csv', 'json')] for c in old.SETS})
    if (out / 'summary.json').exists():
        prev = json.loads((out / 'summary.json').read_text())
        assert prev['identity'] == info and prev['csv_id'] == old.digest(out / 'vehicles.csv')
        print('cached', out, prev['outside'], flush=True)
        return
    agent, cfg, saved = load(path, group, variant, step)
    if variant=='raw':
        from risk06 import Risk
        risk=Risk(agent,saved)
        all_risk=[]
    original=old.policy_actions
    anchors=[]
    def capture(agent,obs,deterministic):
        a=original(agent,obs,deterministic)
        # Within a simulator call every live vehicle shares the same tick.
        tick=round(90*(1-float(obs[0,-2])))
        if variant=='raw' and tick%20==0:
            anchors.append(obs.copy())
        return a
    rows, cohorts = [], {}
    for c in old.SETS:
        anchors.clear()
        with patch.object(old,'policy_actions',capture):
            batch, frames, _ = old.collect(agent, cfg, c)
        if variant=='raw':
            idx=np.flatnonzero(frames['tick']%20==0)
            idx=idx[np.argsort(frames['call_idx'][idx], kind='stable')]
            obs=np.concatenate(anchors)
            assert np.array_equal(np.rint((1.-obs[:,-2])*90),frames['tick'][idx])
            scores=risk.scores(obs,frames['action'][idx])
            for i,(p,h,j) in zip(idx,scores,strict=True):
                row=batch[int(frames['vehicle_idx'][i])]
                t=int(frames['tick'][i])
                if t==0:
                    row.update(start_P=p,start_H3=h,start_H3_P=j)
                first=int(row['first_incident_tick'])
                if not row['starts_inside_goal_radius'] and (first<0 or first>=t):
                    all_risk.append(dict(map_id=row['map_id'],tick=t,
                        until_first=first-t+1 if first>=0 else 0,P=p,H3=h,H3_P=j))
        initial = frames['tick'] == 0
        assert frames['vehicle_idx'][initial].tolist() == list(range(256))
        for r, (x, y, _, _, yaw) in zip(batch, frames['pre'][initial]):
            delta = math.atan2(r['goal_y'] - y, r['goal_x'] - x) - yaw
            angle = math.degrees(math.atan2(math.sin(delta), math.cos(delta)))
            arrival = r['steps'] * old.DT
            r.update(mode='ego', label=f'{group}_{variant}', group=group, variant=variant, step=step,
                     angle_deg=abs(angle), signed_angle_deg=angle, outcome=r['out'],
                     arrival_s=arrival if r['success'] else None, safe_arrival_s=arrival if r['safe'] else None)
        rows.extend(batch)
        cohorts[c] = counts(batch)
        print(group, variant, c, cohorts[c], flush=True)
    outside = [r for r in rows if not r['starts_inside_goal_radius']]
    assert len(rows) == 768 and len(outside) == 736
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        table = Path(tmp) / 'vehicles.csv'
        with table.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        if variant=='raw':
            for name,data in [('paired_risk',risk.pairs(old,cfg)),('risk',all_risk)]:
                with (out/(name+'.csv')).open('w',newline='') as f:
                    writer=csv.DictWriter(f,fieldnames=list(data[0]))
                    writer.writeheader()
                    writer.writerows(data)
        result = dict(identity=info, csv_id=old.digest(table), all=counts(rows),
                      outside=counts(outside), by_cohort=cohorts)
        summary = Path(tmp) / 'summary.json'
        summary.write_text(json.dumps(result, indent=2) + '\n')
        table.replace(out / table.name)
        summary.replace(out / summary.name)
    print(group, variant, 'outside', result['outside'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('group', choices=['R0-LR','G0', 'G1', 'G2', 'G3'])
    parser.add_argument('--variant', required=True, choices=['raw', 'ema'])
    args = parser.parse_args()
    evaluate(args.group, args.variant)
