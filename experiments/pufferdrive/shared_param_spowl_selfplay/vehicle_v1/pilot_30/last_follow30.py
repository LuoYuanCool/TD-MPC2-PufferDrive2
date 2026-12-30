"""Read-only final maturity follow-up at the sealed endpoint. No training imports or writes to training state."""
from sim30 import *
from collections import defaultdict
def due_at(k):
    due=defaultdict(list)
    for line in (J/'logs/enroll.jsonl').read_text().splitlines():
        r=json.loads(line)
        kind=r['name'];assert kind in ('F','N','R')
        if k-r['k'] not in ((1000,3000,5000,10000) if kind=='F' else (1000,5000,10000,30000)):continue
        assert len(r['sampled'])<=8
        for m in r['eligible'] if kind=='R' and k-r['k']==1000 else r['sampled']:
            assert m in pool and m in r['eligible']
            due[m].append([kind,r['k']])
    assert sum(map(len,due.values()))<=128
    return due
def run():
    gate=lock('end_follow');k=350000
    done=json.loads((J/'proof/final.json').read_text())
    assert done['run']==RUN and done['k']==k and done['committed']==sha(J/'logs/committed.csv')
    due=due_at(k)
    dst=J/'proof/follow_350000.json'
    if dst.exists():
        assert json.loads(dst.read_text())['actor']==done['actor'];return
    status('end_follow',k,'testing',n=len(due))
    a,h=get_actor(k);assert h==done['actor']
    sm=Simulator(a)
    sent=json.loads((J/'packet/0.json').read_text())['sentinel']
    fixed=[q['m'] for q in sent]
    allres=sm.drive([job(m) for m in sorted(set(fixed)|set(due))])
    res=[v for v in allres if v['m'] in due]
    streak=defaultdict(int);first={};lost=set()
    for u in range(0,k,1000):
        p=json.loads((J/f'packet/{u}.json').read_text())
        for q in p['records']:
            m=q['m']
            if m not in due:continue
            if q['y']==0:
                first.setdefault(m,u);streak[m]+=1
                if streak[m]>=3:lost.discard(m)
            else:
                streak[m]=0
                if m in first:lost.add(m)
    for v in res:
        m=v['m']
        v['reasons']=due[m];v['key']=key(s.roster[m])
        if v['y']==0:v['group']='F' if m not in first else 'K' if streak[m]>=2 else 'R+' if m in lost else 'F+'
        else:v['group']='R' if m in first else 'N'
    data=dict(k=k,run=RUN,actor=h,n=len(res),frames=sm.frames,records=res,sentinel=[v for v in allres if v['m'] in fixed],unique=len(allres))
    for v in allres:
        for field in ('x','a','p','j'):v.pop(field,None)
    atom(dst,data,True)
    status('end_follow',k,'complete',n=len(res));print('endpoint follow',len(res),sm.frames)
if __name__=='__main__':run()
