"""Lightweight read-only guard on all completed rounds, independent of the trainer."""
import sys,json
from pathlib import Path
from collections import Counter
J=Path('job')
def check(k):
 root=J/k;paths=sorted(root.glob('*/done.json'))[1:];record=[]
 for r,f in enumerate(paths,1):
    q=json.loads((f.parent/'round.json').read_text())
    b=q['basis'];c=q['candidates'];l=q['selected']['pick']
    slots=[c[t] for t in ('G1','Gq','GM1','GMq')]
    assert r==q['r'] and q['parent']==c['origin']['hash'] and q['version']==c[l]['hash']
    if l!='origin':continue
    assert all(s['reason']!='eligible' for s in slots)
    reasons=Counter(s['reason'] for s in slots);copies=[s['shared'] for s in slots]
    good=b['rankG']>=1 and b['G']['nonzero']>0 and (b['model']['nonzero'] or not q['world']['F']) and max(q['saturation'])<.999 and min(s['rms'] for s in slots)>0
    unique=len({s['hash'] for s in slots})
    if not good or unique!=4:print('INSPECT',k,r,good,unique,reasons,flush=True);sys.exit(1)
    record.append((r,q['zeros'],dict(reasons)))
 streak=q['zeros']
 if streak>=3:
    z=record[-streak:];assert z[0][0]+streak-1==r
    print(k,r,'zeros',streak,'signals ok, distinct proposals, veto',dict(sum([Counter(v) for _,_,v in z],Counter())))
for k in 'AB':check(k)