"""One checkpoint, one traffic mode. No planning, intervention or policy selection."""
import argparse
import json
import os
import sys
from time import perf_counter

import numpy as np
import torch

from cohorts17 import V, ROOT, OUT, OLD, SIZES, digest, directory, key, read, write

CORR = ROOT / 'correction'
BASE = 'pilot_05_ego/R0-LR/checkpoints/inference-ema-00350000.pt'
HISTORY = ('old350', 'I909', 'I910', 'I911')
CURRENT = ('ema', 'warm', 'D')


def archive(name, traffic, split, sha):
    if name not in HISTORY:
        return None
    parent = name.replace('old350', 'A')
    if traffic == 'self':
        if name == 'old350' or split not in ('test', 'replication'):
            return None
        src = V / 'selfplay_check_10/out' / name / ('self.csv' if split == 'test' else 'replication.csv')
        assert sha == json.loads((OLD / name / 'done.json').read_text())['actor']
    elif split in ('test', 'dev'):
        src = (V / 'pilot_09_policy/A' if name == 'old350' else OLD / name) / f'{split}.csv'
    elif split in ('replication', 'holdout'):
        src = OLD / split / f'{parent}.csv'
    else:
        return None
    if traffic == 'womd':
        assert json.loads(src.with_suffix('.json').read_text())['checkpoint'] == sha
    return src


def actor(model11, layout):
    # Architecture only. Never use another experiment's parameters as a template.
    model11.cv4.base.enforce_strict_fp32(20261119, label='pilot17/eval')
    ag, _, _ = model11.create_agent(layout, dict(seed=1, awm=False, gru=False), compile_flag=False)
    ag.model.eval()
    return ag


def infer(traffic, ema, head, smoke):
    os.environ['P11_WOMD'] = '1' if traffic == 'womd' else '0'
    sys.path.insert(0, str(V / 'pilot_11'))
    import model11
    from common_sp import EVAL_SEED
    model11.env._private_bridge.__globals__['BUILD'] = ROOT / 'cache'
    if smoke:
        mid = int(read(OUT / 'rosters/near_train.csv')[0]['map_id'])
        e = model11.VehicleEnv(directory('train'), 1, EVAL_SEED, 1, map_ids=[mid],
                              evaluation=True, condition_mode='default', route='Global')
        try:
            ag = actor(model11, e.envs[0])
            if traffic == 'womd':
                import collect17 as c
                c.device = 'cpu'
                model = c.install(ag.model.state_dict(), e.envs[0])
        finally:
            e.close()
    elif traffic == 'womd':
        import collect17 as c
        model = c.load_policy(ema=ema, where='cpu')
    else:
        ck = torch.load(ema, weights_only=True, map_location='cpu', mmap=True)
        assert ck['gradient_updates'] == 350000 and ck['variant'] == 'ema'
        ag = actor(model11, ck['native_layout'])
        model = ck['model']
        ag.model._encoder.load_state_dict({k[9:]: v for k, v in model.items() if k.startswith('_encoder.')})
    if traffic == 'womd':
        def predict(rows, maps):
            y, t = c.rollout(rows, maps, model if head is None else head)
            return [dict(**r, outcome=i, steps=j) for r, i, j in zip(rows, y, t, strict=True)]
        return predict
    from eval11 import rollout
    if not smoke:
        weights = model if head is None else head
        ag.model._pi.load_state_dict({k[4:]: v for k, v in weights.items() if k.startswith('_pi.')})

    def predict(rows, maps):
        # eval11 controls every vehicle with this Actor, even after the peer's first event.
        return [r for r in rollout(ag, False, maps, rows, True) if r['is_sdc'] and r['initial_distance'] >= 2]
    return predict


def run(name, traffic):
    smoke = name == 'smoke'
    batch = 48 if traffic == 'womd' else 16
    head = None
    if smoke:
        ema = sha = base_sha = None
        jobs = {'smoke': [dict(r, cohort='train') for r in read(OUT / 'rosters/near_train.csv')[:16]]}
    else:
        assert (CORR / 'round9.pt').is_file(), 'Final evaluation follows all correction updates'
        ema = (V if name in HISTORY else ROOT) / BASE
        base_sha = sha = digest(ema)
        if name not in ('ema', 'old350'):
            cp = OLD / name / 'actor.pt' if name in HISTORY else CORR / ('warm.pt' if name == 'warm' else 'round9.pt')
            ck = torch.load(cp, map_location='cpu', weights_only=True)
            assert ck['step'] == (256 if name == 'warm' else 2560) and ck['parent_id'] == base_sha
            assert ck['seed'] == (int(name[1:]) if name.startswith('I') else 909)
            sha, head = digest(cp), ck['head']
        frozen = json.loads((OUT / 'rosters/manifest.json').read_text())
        jobs = {}
        for split in SIZES:
            path = OUT / 'rosters' / f'{split}.csv'
            assert digest(path) == frozen['sha256'][split]
            jobs[split] = [dict(r, cohort=split) for r in read(path)]
    predict = None
    for split, cases in jobs.items():
        start = perf_counter()
        folder = OUT / split / traffic
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f'{name}.csv'
        info = path.with_suffix('.json')
        prev = archive(name, traffic, split, sha)
        manifest = digest(OUT / 'rosters' / f'{split}.csv') if not smoke else None
        if info.is_file() and not smoke:
            saved = json.loads(info.read_text())
            assert (saved['checkpoint'], saved['encoder'], saved['manifest'], saved['output']) == (
                sha, base_sha, manifest, digest(path))
            print('verified', split, traffic, name, flush=True)
            continue
        if prev is not None:
            rows = read(prev)
        else:
            if predict is None:
                predict = infer(traffic, ema, head, smoke)
            maps = directory('train' if smoke else split)
            source = cases
            if traffic == 'self' and split == 'test':
                # Historical self-play batches include 32 start-in-goal maps
                # before filtering them out of both the SDC roster and denominator.
                from eval11 import scenarios
                _, source = scenarios('self')
            rows = []
            for i in range(0, len(source), batch):
                rows.extend(predict(source[i:i+batch], maps))
        assert list(map(key, cases)) == list(map(key, rows)), (traffic, name, split)
        data = [dict(**case, outcome=int(r['outcome']), steps=int(r['steps']))
                for case, r in zip(cases, rows, strict=True)]
        assert all(0 <= r['outcome'] <= 3 and 1 <= r['steps'] <= 90 for r in data)
        write(path, data)
        metadata = dict(model=name, traffic=traffic, split=split, checkpoint=sha, encoder=base_sha,
                        manifest=manifest, output=digest(path), source=str(prev) if prev else 'simulator',
                        counts=np.bincount([r['outcome'] for r in data], minlength=4).tolist(),
                        sdc_steps=sum(r['steps'] for r in data), seconds=perf_counter()-start)
        info.write_text(json.dumps(metadata, indent=2))
        print(name, traffic, split, metadata['counts'], metadata['source'], round(metadata['seconds'], 2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('traffic', choices=('womd', 'self'))
    p.add_argument('model', choices=CURRENT + HISTORY + ('smoke',))
    args = p.parse_args()
    run(args.model, args.traffic)
