"""Read-only replay of the frozen generator. Compare serialized bytes, including tuple-to-array conversion."""
import gate23
from pathlib import Path
import hashlib,json
seen=[]
def compare(f,data):
    raw=json.dumps(data,indent=2).encode()
    got=Path(f).read_bytes()
    assert raw==got, (f, [k for k in data if json.loads(raw)[k]!=json.loads(got).get(k)])
    print('MATCH',f,hashlib.sha256(raw).hexdigest())
    seen.append(f)
gate23.freeze=compare
gate23.main()
assert seen==['p0_gate.json','stage120_gate.json','status.json']
