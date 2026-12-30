"""Compare the two independent warm starts and actual inputs. Never transfers model state."""
import json, hashlib
from pathlib import Path
def rd(p):return json.loads(p.read_text())
j=Path('job')
s={}
for name in ('D','B'):
    p=j/name
    ck=rd(p/'ck/latest.json')
    assert ck['run']==(p/'run_id').read_text().strip() and ck['k']==0 and ck['world']==10016
    v=rd(p/'proof/zero.json')
    assert v['optimizer_states']==[0,0] and v['world']==10000 and v['k']==0
    ready=rd(p/'proof/ready.json')
    assert ready['model']==v['model'] and ready['actor']==v['actor']
    s[name]=dict(**ready,dyn=v['dynamics'],lives=v['lives'],rows=v['rows'])
different=[x for x in s['B'] if s['D'][x]!=s['B'][x]]
print("paired data keys",list(s['D']),"different",different,"n_roots",len(s['D']['roots']))
assert not different and len(s['D']['roots'])
f=j/'matched.json'
f.with_suffix('.tmp').write_text(json.dumps(s['D']))
f.with_suffix('.tmp').replace(f)
