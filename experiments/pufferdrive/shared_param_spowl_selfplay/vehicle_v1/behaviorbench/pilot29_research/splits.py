"""Proposed new experiment roster. No changes to any existing admissions or map files."""
import csv,json,numpy as np,hashlib
from pathlib import Path
Z=Path(__file__).resolve().parent
B=Z.parent;A=B/'storage';V=B.parent;P=V/'pilot_29'
def js(p):return json.loads(p.read_bytes())
def rows(p):
    with p.open() as f:return list(csv.DictReader(f))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def order(sid):return hashlib.sha256(('P29-BB-design-v1|'+sid).encode()).hexdigest()
def write(n,fields,items):
    p=Z/n
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(items)
    return digest(p)
def main():
    pool={int(r['map_id']):r for r in rows(P/'job/proof/pool.csv')}
    assert set(pool)==set(js(P/'rosters/legal.json')['train'])-set(js(P/'watch.json')) and len(pool)==5428
    dev=rows(P/'official/dev.csv')
    assert len(dev)==768 and set(pool).isdisjoint(int(r['map_id']) for r in dev)
    pilot={int(r['m']) for r in js(P/'job/packet/130000.json')['records']}
    search=set(np.random.default_rng(291307).choice(sorted(pool),384,replace=False).tolist())
    assert len(pilot)==96 and not (pilot|search)-pool.keys()
    picked=sorted(pool.keys()-pilot-search,key=lambda m:order(pool[m]['scenario_id']))[:384]
    assert len(picked)==384 and not (search|pilot)&set(picked)
    fit=sorted(pool.keys()-set(picked))
    bb={r['scenario_id'] for r in rows(A/'results/official/pilot29/episodes.csv')}
    train={r['scenario_id'] for r in rows(V/'manifests/train.csv')}
    extra=set()
    for k,v in js(P/'official/lock.json')['hashes'].items():
        f=P/f'official/{k}.csv';assert digest(f)==v
        extra.update(r['scenario_id'] for r in rows(f))
    ids=[r['scenario_id'] for r in list(pool.values())+dev]
    assert len(ids)==len(set(ids)) and set(ids)<=train and not train&bb
    # These manifests are SDC rosters. Any future peer expansion must stay on the same scenarios.
    lens={};hashes={}
    for name,sel in [('fit',[pool[m] for m in fit]),('mechanism',[pool[m] for m in picked]),('dev',dev)]:
        lens[name]=len(sel)
        hashes[name]=write(name+'.csv',['map_id','scenario_id','track_id','initial_distance','bearing_deg','v0'],sel)
    # Optional, evaluation-only support. No raw trajectory, map or target is materialized.
    legacy={js(f)['sid'] for f in (A/'coverage').glob('*.json') if f.stem.isdigit()}
    assert len(legacy)==10000
    deny=train|bb|extra|legacy
    ordered=js(A/'womd_v1_3_1/ordered.json')
    spare=sorted({s for s,i,off,bad in ordered if not bad and s not in deny},key=order)
    assert len(spare)>=2048 and len(bb)==1781 and len(train)==10000
    # For one post-selection audit only. Just scenario IDs. Do not train on validation data.
    reserve=[{'order':i,'scenario_id':s} for i,s in enumerate(spare[:2048])]
    hashes['audit_candidates']=write('audit_candidates.csv',['order','scenario_id'],reserve)
    result=dict(folds=lens,rosters_sha256=hashes,mechanism_intersection_probe=0,anchor_win_probe_in_fit=len(pilot|search),
        train_source=len(train),benchmark_scenarios=len(bb),legacy_validation=len(legacy),separate_source_candidates=len(spare),audit_reserve=len(reserve),fit_or_mechanism_or_dev_overlap_with_bb=len(set(ids)&bb),reserved_overlap_with_exclusions=len(set(spare[:2048])&deny))
    (Z/'splits.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)
if __name__=='__main__':main()
