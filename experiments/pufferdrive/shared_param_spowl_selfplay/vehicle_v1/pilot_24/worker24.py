"""One frozen policy version. Base F comparisons never read the assisted sequence labels."""
from sequence24 import *
from search24 import library,propose
from plan24 import SEED
import shutil
basepath=Path('fast/pairs')
class BaseF(Cycle):
    def run(self,jobs):
        assert all(j['m'] in self.allowed for j in jobs)
        return super().run(jobs)

def basis(k,v,allowed):
    path=basepath/f'{k}.base.pt'
    if k==100000:
        p=get('bulk/history/100000.pt')
        assert p['sha']==rd('evidence/point.json')['sha'] and v==rd('evidence/probe_data.json')['init']
        pre=get('fast/archive99.pt')['hist']
        index=history()
        long=dict(index=index,repeat={m:h for m,h in index.items() if pre[m].get('streak',0)>=2},front={},schedule={},last={m:int(h['y']) for m,h in pre.items() if m in allowed},priority={},pending={})
        for field in ['mem','hist']:p[field]={m:h for m,h in p[field].items() if m in allowed}
        p.update(guards=[],ehist={})
        for end in ['.json','.ce.json','.trace.json']:
            shutil.copyfile('bulk/history/100000'+end,basepath/('100000'+end))
        shutil.copyfile('../pilot_22/bulk/Common/pairs/100000.success.pt',basepath/'100000.success.pt')
        write('evidence/source100.json',dict(original=p['sha'],P24C=v,legacy='zero readout, identical actions',retained=len(p['mem']),uniform=len(p['ce'])))
    else:
        prev=get(basepath/f'{k-1000}.pt');long=prev.pop('long24')
        assert prev['version24']==rd(basepath/f'{k-1000}.done.json')['version']
        if not path.exists():
            c=BaseF('P24C',path,k,prev,v)
            c.out=basepath;c.allowed=allowed;c.pool=sorted(allowed)
            c.finish()
        p=get(path);assert p['sha']==v
    trace=rd(basepath/f'{k}.trace.json')
    actual=get(basepath/f'{k}.success.pt')
    assert all(t['m'] in allowed for t in trace) and all(x[0] in allowed for g in p['ce'] for x in g)
    assert set(p['mem'])<=allowed and set(p['hist'])<=allowed and all(t['m'] in allowed for t in p['pairs'])
    b={r['m']:r for r in trace if r['how']=='auto'}
    assert set(actual)=={m for m,r in b.items() if yes(r)}
    for m,r in actual.items():assert eq(b[m],r)
    b.update(actual)
    return p,b,long

def recover(sim,failed,bank,labels,k,notes):
    # Student prefix on the actual trajectory before a second intervention.
    for i,m in enumerate(labels):
        if sim.limit-sim.runs<19:break
        b=labels[m]['interval'][1];q=[1,3,6][(k//1000+i)%3]
        if q>=min(b,failed[m]['T']):continue
        tape=bank[m]['a'][q:b]
        alt=[tape]+[np.clip(tape*f,-1,1) for f in (.9,.75,1.1,.5)]+[tape[:-j] for j in (1,3) if len(tape)>j]+[bank[m]['a'][q-1:b-1],bank[m]['a'][q+1:b+1]]
        alt=[a for a in alt if len(a)]
        rr=sim.run([full(m,a,'deviation',q) for a in alt],'deviation')
        ok=[j for j,r in enumerate(rr) if yes(r) and changes(r)]
        mix=sim.run([full(m,alt[j],'mix',q) for j in ok],'select')
        if not ok:continue
        u=min(range(len(ok)),key=lambda j:(not yes(mix[j]),changes(rr[ok[j]]),ok[j]))
        j=ok[u];r=rr[j]
        late=np.vstack([r['pi'][q],alt[j][:-1]])
        hold=sim.run([full(m,late,'delay',q)],'heldout_delay')[0]
        notes.append(dict(m=m,q=q,b=b,choice=j,ok=ok,mix=mix[u]['y'],delay=hold['y'],hash=r['hash'],applied=changes(r)))
        labels[m]=dict(r,interval=(q,min(r['T'],q+len(alt[j]))),group='recover',source='deviation',version=k)

def run(k,st):
    l=lock('data');begin=time.monotonic()
    freeze('refresh',['worker24.py','sequence24.py','sim24.py','search24.py','worker22.py','collect17.py','rosters/legal.json'])
    assert k in range(100000,140000,1000)
    v=digest(st);marker=basepath/f'{k}.done.json'
    if marker.exists():
        assert rd(marker)['version']==v
        print('reuse',k);return
    init(st,True);allowed=set(scope()['train'])
    p,auto,h=basis(k,v,allowed);index=h['index'];front=h['front']
    budget=min(144,max(0,696-p['info']['runs']))
    sim=Simulation(str(k),budget,allowed)
    # Schedule follow-up on maps with recent supervision. Sample at the three requested offsets.
    due=h['schedule'].pop(k,{})
    rg=np.random.default_rng([SEED+3,k])
    order=rg.permutation(sorted(set(due)|set(h['priority']))).tolist()
    order.sort(key=lambda m:(m not in due,m not in h['priority'],m in h['repeat'],h['priority'].get(m,k)))
    if k==100000:order.extend([m for m in index if index[m]['group']=='regressed'])
    revisit=[m for m in order if m not in auto][:min(32,budget)]
    for r in sim.run([sample(m) for m in revisit],'auto'):auto[r['m']]=r
    follow=[dict(m=m,origin=u,delta=k-u,y=auto[m]['y'] if m in auto else None) for m,origins in due.items() for u in origins]
    current={m:r for m,r in auto.items() if yes(r)}
    fail={m:r for m,r in auto.items() if not yes(r)}
    live={}
    for m,r in current.items():
        front.pop(m,None);h['priority'].pop(m,None);h['pending'].pop(m,None)
        repeat=h['last'].get(m)==0 and m in index
        tag='stable' if repeat else 'recent'
        live[m]=dict(r,group=tag,source='current',version=k)
        index[m]=dict(k=k,file=str(basepath/f'{k}.paths.pt'),group=tag)
        if repeat:h['repeat'][m]=index[m]
    for m,r in fail.items():
        if m in index:
            h['priority'].setdefault(m,k)
            index[m]={**index[m],'group':'regressed'}
    h['last'].update({m:r['y'] for m,r in auto.items()})
    save(basepath/f'{k}.paths.pt',current)
    fresh=[m for m in fail if m not in index]
    links=[];new={};jobs=[]
    if fresh and budget-sim.runs>=8:
        lib=library(p['hist'])
        for m in fresh[:min(8,(budget-sim.runs)//8)]:
            js,nn=propose(m,auto[m],p['hist'],lib,k,False)
            assert set(nn)<=allowed and m not in nn
            jobs.extend(js);links.append(dict(m=m,sources=nn))
    result=sim.run(jobs,'new')
    good=[(i,r) for i,r in enumerate(result) if yes(r) and changes(r)][:max(0,budget-sim.runs-24)]
    mixes=sim.run([full(r['m'],r['a'][:r['L']],'mix') for i,r in good],'new_select')
    for a in links:
        m=a['m'];choices=[(not yes(t),changes(r),i) for (i,r),t in zip(good,mixes) if m==r['m']]
        if not choices:continue
        _,_,i=min(choices);r=result[i]
        a['winner']=i%8
        new[m]=dict(r,group='new',source='conditional',interval=(0,min(r['T'],r['L'])),version=k)
        h['priority'][m]=k;h['pending'][m]=dict(k=k,file=str(basepath/f'{k}.assist.pt'),group='new')
    # A previously learned conditional path remains conditional until the next F(0) succeeds.
    candidates=[m for m in fail if m not in new and (m in index or m in h['pending'])]
    candidates.sort(key=lambda m:(m not in front,h['priority'].get(m,k)))
    rem=budget-sim.runs
    ids=candidates[:max(0,(rem-(19 if rem>=25 else 0))//6)]
    bank=records({**index,**h['pending']},ids)
    labels,release=handover(sim,bank,{m:fail[m] for m in ids},front,k)
    notes=[];recover(sim,fail,bank,labels,k,notes)
    for m in labels:
        if m not in index:labels[m]['group']='new'
    assisted={**labels,**new}
    save(basepath/f'{k}.assist.pt',assisted)
    live.update(assisted)
    n=len(range((-k)%16,1000,16));path=basepath/f'{k}.seq.pt'
    o=batches({m:x for m,x in index.items() if m not in fail},live,k,n,path)
    taught=set(sum(o['plan'],[]))
    for delta in (1000,5000,10000):
        for m in sorted(taught):h['schedule'].setdefault(k+delta,{}).setdefault(m,[]).append(k)
    extra=dict(k=k,version=v,base=p['info']['runs'],base_frames=p['info']['steps'],budget=budget,queries=sim.runs,frames=sim.frames,hits=sim.hits,library=len(index),repeat=len(h['repeat']),pending=len(h['pending']),active=len(h['priority']),current=len(current),new=len(new),release=len(labels),secondary=len(notes),unique=o['unique'],maxuse=o['maxuse'],quota=o['quota'],fill=o['empty'],future=o['future'],follow=len(follow),observed=sum(t['y'] is not None for t in follow),batch_hash=sha(path),seconds=time.monotonic()-begin)
    write(basepath/f'{k}.monitor.json',dict(release=release,secondary=notes,retrieval=links,follow=follow,forks=sim.log,auto={m:r['y'] for m,r in auto.items()},learned=sorted(taught)))
    save(basepath/f'{k}.pt',dict(p,version24=v,long24=h))
    write(marker,extra);print('DATA',extra,flush=True)
if __name__=='__main__':
    k=int(sys.argv[1]);st=with_plan(get('fast/parent.pt')) if k==100000 else get(f'fast/online/{k}.pt')['model']
    run(k,st)
