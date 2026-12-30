"""Training cost and gradient summaries, plus matched fixed-input model diagnostics."""
import json
from pathlib import Path
import sys

import numpy as np
from summary11 import write


def metrics(base):
    costs, diagnostics = [], []
    trace = None
    for group in 'ABCD':
        root = base/group
        if not (root/'logs/complete.json').exists():
            continue
        cfg = json.loads((root/'configs/resolved.json').read_text())
        stats = json.loads((root/'logs/complete.json').read_text())
        logs = [json.loads(line) for line in (root/'logs/training.jsonl').read_text().splitlines()]
        assert stats['gradient_updates'] == stats['training_world_steps'] == 300000
        norms = np.array([r['metrics']['pi_grad_norm'] for r in logs])
        assert len(norms) == 150 and np.isfinite(norms).all()
        costs.append(dict(group=group, parameters=cfg['runtime']['trainable_parameters'],
            peak_allocated_mib=max(r['peak_gpu_bytes'] for r in logs)/2**20,
            train_hours=stats['train_seconds']/3600, wall_hours=stats['wall_seconds']/3600,
            agent_transitions=stats['training_agent_transitions'],
            actor_grad_median=np.median(norms), actor_grad_p95=np.percentile(norms,95),
            actor_grad_max=norms.max(), actor_grad_clip_fraction=np.mean(norms>cfg['grad_clip_norm']),
            actor_grad_cv=norms.std()/norms.mean(), first_risk=stats['first_risk']))
        for step in (100000, 200000, 300000):
            d = json.loads((root/f'eval/{step}/diag.json').read_text())
            if trace is None:
                trace = d['trace_sha256']
            assert trace == d['trace_sha256'] and d['step'] == step
            for row in d['forecast']:
                diagnostics.append(dict(group=group, step=step, **row))
    write(base/'training_cost.csv', costs)
    write(base/'forecast.csv', diagnostics)


if __name__ == '__main__':
    metrics(Path(sys.argv[1]))
