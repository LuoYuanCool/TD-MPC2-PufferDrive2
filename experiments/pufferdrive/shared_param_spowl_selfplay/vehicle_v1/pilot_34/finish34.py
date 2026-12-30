"""Only due, post-optimization t=0 retests, no packet or update at k=350000."""
from sim34 import *
from packet34 import followrow
from clock34 import FOLLOW
def finish():
 gate=lock('followend')
 end=J/'diagnosis/follow350.json'
 if end.exists():return
 ck=json.loads((J/'proof/final.json').read_text());c,h=get_actor(350000)
 assert ck['run']==RUN and ck['actor']==h and ck['k']==350000
 chosen=[json.loads(l) for l in (J/'logs/enroll.jsonl').read_text().splitlines()]
 due=[dict(**p,gap=gap) for p in chosen for gap in FOLLOW if p['k']+gap>=350000]
 assert len(due)==sum(ck['pending'].values())
 ids=[v['m'] for v in due if v['k']+v['gap']==350000]
 assert len(set(ids))==len(ids)<=16
 sim=Sim({'C':c})
 rows=[]
 for v,r in zip((z for z in due if z['k']+z['gap']==350000),sim.drive([job(m) for m in ids])):
    assert r['m']==v['m'] and r['ids'].tolist()==v['ids']
    rows.append(followrow(v,r,350000))
 assert sim.count==len(rows)==len(ids)
 atom(end,dict(run=RUN,actor=h,k=350000,follow=rows,out_of_horizon=[v for v in due if v['k']+v['gap']>350000]),True)
 print('END_RETEST',len(rows),len(due)-len(rows))
if __name__=='__main__':finish()
