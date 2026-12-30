"""Nontraining check of prior clean successes at the same 1k checkpoint."""
from sim28 import *
d=Driver(1000)
z=load(J/'packets/0.pt')
old={r['m'] for r in z['old'] if not r.get('stress')}
new={r['m'] for r in z['new'] if r['group']=='N'}
log=json.loads((J/'packets/0.json').read_text())
center=set(map(int,log['auto']))
assert new<=center and not old.intersection(center)
groups={'old_short':old,'first_taught':new,'others':center-new}
rows={}
for name,ids in groups.items():
 ids=sorted(ids)
 results=d.drive([free(s.roster[m]) for m in ids],True)
 rows[name]=[dict(m=m,T=r['T'],y=r['y']) for m,r in zip(ids,results)]
 print(name,len(ids),np.bincount([r['y'] for r in results],minlength=4))
truth={r['m']:r['y'] for r in json.loads((J/'eval/retention_1000.json').read_text())['tests']}
assert truth=={r['m']:r['y'] for r in rows['first_taught']}
atom(J/'eval/anchors_1000.json',dict(k=1000,sha=d.sha,rows=rows),True)
