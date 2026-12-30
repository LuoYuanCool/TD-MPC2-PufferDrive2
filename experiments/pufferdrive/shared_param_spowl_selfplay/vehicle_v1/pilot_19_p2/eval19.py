"""One checkpoint, one traffic mode. No planning, intervention or policy selection."""
import argparse
import json
import os
import sys
from time import perf_counter

import numpy as np
import torch

from cohorts17 import V, ROOT, OUT, OLD, SIZES, digest, directory, key, read, write

BASE = 'pilot_05_ego/R0-LR/checkpoints/inference-ema-00350000.pt'
def actor(model11, layout):
    # Architecture only. Never use another experiment's parameters as a template.
    model11.cv4.base.enforce_strict_fp32(20261119, label='pilot19/eval')
    ag, _, _ = model11.create_agent(layout, dict(seed=1, awm=False, gru=False), compile_flag=False)
    ag.model.eval()
    return ag


def infer(traffic, ema, head):
    os.environ['P11_WOMD'] = '1' if traffic == 'womd' else '0'
    sys.path.insert(0, str(V / 'pilot_11'))
    import model11
    from common_sp import EVAL_SEED
    model11.env._private_bridge.__globals__['BUILD'] = ROOT / 'cache'
    if traffic == 'womd':
        import collect17 as c
        ck=c.get(ema)
        assert ck['gradient_updates']==350000 and ck['variant'] in ('raw','ema')
        c.device='cpu'
        env=c.environment([c.roster[c.train[0]]],c.TROOT)
        try:model=c.install(ck['model'],env.envs[0])
        finally:env.close()
    else:
        ck = torch.load(ema, weights_only=True, map_location='cpu', mmap=True)
        assert ck['gradient_updates'] == 350000 and ck['variant'] in ('raw','ema')
        ag = actor(model11, ck['native_layout'])
        model = ck['model']
        ag.model._encoder.load_state_dict({k[9:]: v for k, v in model.items() if k.startswith('_encoder.')})
    if traffic == 'womd':
        def predict(rows, maps):
            y, t = c.rollout(rows, maps, model if head is None else head)
            return [dict(**r, outcome=i, steps=j) for r, i, j in zip(rows, y, t, strict=True)]
        return predict
    from eval11 import rollout
    weights = model if head is None else head
    ag.model._pi.load_state_dict({k[4:]: v for k, v in weights.items() if k.startswith('_pi.')})

    def predict(rows, maps):
        # eval11 controls every vehicle with this Actor, even after the peer's first event.
        return [r for r in rollout(ag, False, maps, rows, True) if r['is_sdc'] and r['initial_distance'] >= 2]
    return predict


def run(name,traffic):
    which,kind=name.split('_')
    selected=json.loads((ROOT/'selection.json').read_text())['full']
    where=V/'pilot_18' if which=='H' else ROOT/selected[['P','M'].index(which)]
    ema=where/BASE
    if kind=='raw':ema=ema.parent/'step-00350000.pt'
    base_sha=digest(ema)
    head=None
    if kind=='A':
        assert which in ('P','H')
        cp=(ROOT if which=='P' else where)/'formal/A/round9.pt'
        sha=digest(cp)
        done=json.loads((cp.parent/'complete.json').read_text())
        assert done['actor']==sha and done['parent']==base_sha
        ck=torch.load(cp,map_location='cpu',weights_only=True)
        assert ck['step']==2560 and ck['seed']==909 and ck['parent_id']==base_sha
        head=ck['head']
    else:
        assert kind in ('raw','ema')
        sha=base_sha
    lock=json.loads((OUT/'rosters/lock.json').read_text())
    predict=None
    batch=48 if traffic=='womd' else 16
    for split,n in lock['sizes'].items():
        start=perf_counter()
        roster=OUT/'rosters'/f'{split}.csv'
        manifest=digest(roster)
        assert manifest==lock['hashes'][split]
        cases=[dict(r,cohort=split) for r in read(roster)]
        assert len(cases)==n
        folder=OUT/split/traffic
        folder.mkdir(parents=True,exist_ok=True)
        path=folder/f'{name}.csv'
        info=path.with_suffix('.json')
        if info.is_file():
            saved=json.loads(info.read_text())
            assert (saved['checkpoint'],saved['encoder'],saved['manifest'],saved['output'])==(sha,base_sha,manifest,digest(path))
            continue
        source='simulator'
        if name=='H_A':
            prev=V/'pilot_18/eval'/split/traffic/'A.csv'
            meta=json.loads(prev.with_suffix('.json').read_text())
            assert meta['checkpoint']==sha and meta['encoder']==base_sha and meta['output']==digest(prev) and meta['manifest']==manifest
            rows=read(prev)
            source=str(prev)
        else:
            if predict is None:predict=infer(traffic,ema,head)
            maps=directory(split)
            inputs=cases
            if traffic=='self' and split=='test':
                from eval11 import scenarios
                _,inputs=scenarios('self')
            rows=[]
            for i in range(0,len(inputs),batch):rows.extend(predict(inputs[i:i+batch],maps))
        assert list(map(key,cases))==list(map(key,rows))
        data=[dict(**r,outcome=int(o['outcome']),steps=int(o['steps'])) for r,o in zip(cases,rows,strict=True)]
        assert all(0<=r['outcome']<=3 and 1<=r['steps']<=90 for r in data)
        write(path,data)
        counts=np.bincount([r['outcome'] for r in data],minlength=4).tolist()
        t=round(perf_counter()-start,2)
        info.write_text(json.dumps(dict(model=name,traffic=traffic,split=split,checkpoint=sha,encoder=base_sha,
            manifest=manifest,output=digest(path),source=source,counts=counts,seconds=t),indent=2))
        print(name,traffic,split,counts,t,flush=True)

if __name__=='__main__':run(sys.argv[1],sys.argv[2])
