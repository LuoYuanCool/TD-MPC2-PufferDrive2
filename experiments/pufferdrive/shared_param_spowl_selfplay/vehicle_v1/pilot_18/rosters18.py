"""Lock rosters before any policy comparisons. Static initial state and ID only."""
from cohorts17 import *

def main():
    target=OUT/'rosters'
    target.mkdir(parents=True,exist_ok=True)
    assert not (target/'lock.json').exists()
    hist=V/'pilot_17/eval/rosters'
    old=json.loads((hist/'manifest.json').read_text())
    seen={r['scenario_id'] for r in json.loads((MAN/'train.json').read_text())['scenes']}
    reserved={i for x in ['fixed','independent','fresh'] for i in json.loads((MAN/f'{x}.json').read_text())['map_ids']}
    for name,n in SIZES.items():
        path=hist/f'{name}.csv'
        assert digest(path)==old['sha256'][name]
        rows=read(path)
        assert len(rows)==n
        if name!='dev':
            assert not seen.intersection(r['scenario_id'] for r in rows)
            reserved.update(int(r['map_id']) for r in rows)
            seen.update(r['scenario_id'] for r in rows)
        write(target/path.name,rows)
    # All remaining valid SDCs in this validation pool, with no repeated starting scene.
    directory_val=Path(directory('unseen'))
    extra=[]
    duplicate=inside=0
    candidates=sorted(set(range(10000))-reserved)
    for mid in np.random.default_rng(18001).permutation(candidates):
        r=initial(directory_val,int(mid))
        if r['scenario_id'] in seen:duplicate+=1
        elif r['initial_distance']<2:inside+=1
        else:
            seen.add(r['scenario_id'])
            extra.append(r)
    assert extra
    write(target/'extra.csv',extra)
    sizes=dict(**SIZES,extra=len(extra))
    lock=dict(seed=18001,sizes=sizes,candidates=len(candidates),inside=inside,duplicates=duplicate,
              hashes={k:digest(target/f'{k}.csv') for k in sizes})
    print(lock)
    (target/'lock.json').write_text(json.dumps(lock,indent=2))

if __name__=='__main__':main()
