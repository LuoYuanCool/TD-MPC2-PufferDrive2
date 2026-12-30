import prepare as p, mesh
import collections,sys,os
import json,time
from pathlib import Path
mesh.install_fast()
def run():
    records={r[0]:r for q in sorted(p.index.glob('*.json')) for r in json.loads(q.read_bytes())['rows']}
    print('have',len(records),'scenarios')
    if '--raw' in sys.argv:
        cnt=collections.Counter()
        errors=[]
        for i in p.ready_files()[:4]:
            with p.shard(i).open('rb') as f:
                while True:
                    sc=p.read_one(f)
                    if sc is None:break
                    types=set(t.object_type for t in sc.tracks)
                    cnt.update(types)
                    if not types.issubset({1,2,3}):errors.append(sc.scenario_id)
        print('track type counts',cnt,'unhandled types',len(errors))
    stats=collections.Counter()
    test=p.root/'sample'
    test.mkdir(exist_ok=True)
    for name in p.splits.values():
        for q in json.loads((p.A/f'candidates_{name}.json').read_text()):
            if q['sid'] not in records:continue
            row=records[q['sid']]
            path=test/f"m{q['map_id']}_{q['sid']}.bin"
            t=time.monotonic()
            try:
                if not path.exists():num=p.materialize(p.get_scene(row),path,int(q['map_id']),p.shard(row[1]).name)
                result=p.verify(path,q)
                assert int(q['track'])==result['track_id']
                print(name,q['map_id'],q['ego_agent_idx'],'verified',result['abs_error'],'time',round(time.monotonic()-t,2))
                stats['success']+=1
            except Exception as e:
                print(name,q['map_id'],q['ego_agent_idx'],'failed',repr(e))
                stats['mismatch']+=1
            if sum(stats.values())>=10:break
    print(stats)
if __name__=='__main__':run()
