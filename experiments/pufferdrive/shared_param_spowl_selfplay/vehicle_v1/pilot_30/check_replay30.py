"""Verify P30 planner execution against actual first-life rows of a locked full checkpoint."""
from setup30 import *
from phase30 import D_END
from collections import Counter
from train_marks import NEW,CALLED,CHANGED,VALID,SELECTED,CLEAN,EPS
import bank30
def check(k):
 meta=J/f'ck/full_{k}.json' if k!=296497 else J/'ck/latest.json'
 ck=json.loads(meta.read_text()); assert ck['k']==k and ck['run']==RUN and not ck['anchor']
 p=J/'ck'/ck['file']
 assert sha(p)==ck['sha']
 x=torch.load(p,weights_only=False,mmap=True,map_location='cpu')
 assert x['k']==k and x['actor']==ck['actor']
 r=x['replay'];fields=r['fields'];a=fields['action'].numpy()
 t=fields['collection_world_step'].numpy().reshape(-1)
 mark=x['flags']['stamp'][:len(a)]
 new=(t>10000+D_END)&np.isfinite(a).all(1);assert np.array_equal(new,(mark&NEW)!=0)
 changed=(mark&CHANGED)!=0;called=(mark&CALLED)!=0
 assert np.all((mark[changed]&CALLED)!=0) and np.all((mark[called]&(CLEAN|SELECTED))==CLEAN|SELECTED)
 stamped=Counter((int(w),z.tobytes()) for w,z in zip(t[changed],a[changed]))
 actual=Counter();chosen=valid=resets=assigned=0;first=None
 with (J/'logs/collection.jsonl').open('rb') as f:
    block=f.read(ck['offsets']['collection.jsonl']).splitlines()
 assert len(block)==(ck['world']-10000-D_END)//16
 for i,line in enumerate(block,1):
    z=json.loads(line);assert z['world']==10000+D_END+i*16
    resets+=len(z['resets']);assigned+=sum(u['selected'] for u in z['resets'])
    if not z['calls']:continue
    q=z['calls'];chosen+=len(q['delta']);valid+=sum(q['valid'])
    for j,d in enumerate(q['delta']):
        act=np.array(q['executed'][j],dtype='f')
        diff=float(abs(act-np.array(q['actor'][j],dtype='f')).max())
        assert diff==d
        if d>EPS:
            actual[z['world'],act.tobytes()]+=1
            if not first:first=dict(world=z['world'],actor=q['actor'][j],executed=q['executed'][j],delta=d)
 assert not stamped-actual
 proof=dict(k=k,sha=ck['sha'],world=ck['world'],rows=r['total_rows'],new=int(new.sum()),committed_called=int(called.sum()),
        committed_changed=int(changed.sum()),distinct_changed=len(stamped),committed_valid=int(((mark&VALID)!=0).sum()),
        selected=assigned,resets=resets,called=chosen,valid=valid,changed=sum(actual.values()),first=first,matched=True)
 atom(J/f'proof/plan_{k}.json',proof,True)
 print(proof)
if __name__=='__main__':check(int(sys.argv[1]))
