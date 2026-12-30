import prepare as q, mesh
import time,json,sys
from pathlib import Path
mesh.install_fast()
p=q.root
checks=[]
with q.shard(0).open('rb') as f:
    for i in range(4):
        start=time.monotonic()
        scene=q.read_one(f)
        sid=scene.scenario_id
        out=p/f'probe_mesh_{i}.bin'
        q.materialize(scene,out,i,q.shard(0).name)
        a=q.sha(p/f'testing_{i}.bin')
        b=q.sha(out)
        print('id',i,'identical',a==b,'seconds',round(time.monotonic()-start,3))
        assert a==b
        checks.append(dict(sid=sid,binary_sha256=a))
(q.Path(q.os.environ['B'])/'mesh_equivalence.json').write_text(json.dumps(checks,indent=2))
