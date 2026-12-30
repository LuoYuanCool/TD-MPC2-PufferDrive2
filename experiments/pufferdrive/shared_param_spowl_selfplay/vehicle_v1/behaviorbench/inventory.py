import os,csv,json,collections,numpy as np,hashlib
from pathlib import Path
A=Path(os.environ['A'])
U=Path(os.environ['U'])
V=Path(os.environ['V'])
D=A/'coverage'
rows=[json.loads(p.read_bytes()) for p in sorted(D.glob('*.json'))]
assert len(rows)==10000 and len(set(r['sid'] for r in rows))==10000
def key(a,s):return int(a),round(float(s),6)
idx=collections.defaultdict(list)
for r in rows:
    for a,t,s,l in r['scores']:
        idx[key(a,s)].append(dict(src=r['i'],sid=r['sid'],track=t,score=s,lane=l))
stats=dict(source_validation=len(rows),pairs=sum(len(q) for q in idx.values()),exit_lanes=sum(x['exits'] for x in rows),observed_scenarios=len(set(r['sid'] for r in rows if r['scores'])))
train=set(r['scenario_id'] for r in csv.DictReader((V/'manifests/train.csv').open()))
stats['training_overlap']=len(train.intersection(r['sid'] for r in rows))
for split in ('interactive1k','random1k'):
    path=U/f'pufferlib/resources/splits/{split}.csv'
    m=list(csv.DictReader(path.open()))
    matches=[dict(**r,**hits[0]) for r in m if len(hits:=idx[key(r['ego_agent_idx'],r['interactivity_score'])])==1]
    dist=[abs((int(x['map_id'])/41800)-(int(x['sid'],16)/2**64)) for x in matches]
    stats[split]=dict(manifest=len(m),distinct_maps=len(set(x['map_id'] for x in m)),max_index=max(int(x['map_id']) for x in m),possible_overlap=len(matches),possible_sid_rank_distance=np.quantile(dist,[.25,.5,.75]).tolist() if dist else [],hash=hashlib.sha256(path.read_bytes()).hexdigest())
    (A/f'candidates_{split}.json').write_text(json.dumps(matches))
print(stats)
(A/'coverage.json').write_text(json.dumps(stats,indent=2))
