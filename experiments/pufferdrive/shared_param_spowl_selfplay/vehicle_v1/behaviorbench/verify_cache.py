import json,os
from pathlib import Path
base=Path(os.environ['A'])/'results/smoke/pilot29/pufferinter'
read=lambda d:[json.loads(r) for r in d.read_text().splitlines()]
q={}
for tt in ('idm','ppo','smart','expert','conditioned_aggr','conditioned_normal','conditioned_caut','conditioned_mix'):
    direct=read(base/'part_0_3'/f'{tt}.jsonl')
    opt=read(base/'cached/part_0_3'/f'{tt}.jsonl')
    assert len(direct)==len(opt)==3
    for x,y in zip(direct,opt):
        for k in ('planning_time_ms','total_time_s'):
            del x[k],y[k]
        assert x==y, (tt,x['map_id'],[(k,v,y[k]) for k,v in x.items() if v!=y[k]])
    q[tt]=dict(cases=len(direct),steps=sum(r['num_steps'] for r in direct),collisions=sum(int(r['collision_rate']) for r in direct))
print(q)
(Path(os.environ['B'])/'cache_equivalence.json').write_text(json.dumps(q,indent=2))
