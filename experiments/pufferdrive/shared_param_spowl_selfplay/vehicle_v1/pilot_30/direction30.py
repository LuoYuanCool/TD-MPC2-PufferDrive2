"""Frozen, closed-loop secants. No probe trajectory can enter a teacher or a task target."""
from segment30 import starts,partials,errors
from net30 import *
from math30_reference import gate30
import numpy as np

def calc(rows,axis,role):
    seen=set();maps=set();obs=[]
    for v in rows:
        if v['axis']!=axis or v['role']!=role or not v.get('significant'):continue
        key=(v['m'],v['k'])
        if key in maps or v['hash'] in seen:continue
        seen.add(v['hash']);maps.add(key)
        obs.append((v['m'],v['D'],v['P'],v['F']))
    n=len(obs);u=len(set(o[0] for o in obs));den=sum(abs(o[1]) for o in obs)
    ep=sum(abs(p-y) for m,y,p,f in obs)/den if den else None
    ef=sum(abs(f-y) for m,y,p,f in obs)/den if den else None
    ag=sum(f*y>0 for m,y,p,f in obs)/n if n else None
    why=('not_estimator' if role=='audit' else 'roots' if n<8 else 'maps' if u<4 else 'den' if den<=1e-12
        else 'F_vs_zero' if ef>=1 else 'F_vs_P' if ef>ep+.05 else 'sign' if ag<=.5 else 'open')
    return dict(n=n,maps=u,EP=ep,EF=ef,A=ag,reason=why,q=gate30(obs) if role=='gate' else None)

def inspect(k,sim,selected,bases,mem,run,keyof,windowhash,limit):
    from sim30 import job
    pi=sim.actors['C'];d=load(J/f'snap/f{k}.pt')
    assert d['run']==RUN and d['k']==k and digest(d['model'])==d['hash']
    dyn=d['model'].eval();rows=[];seen=set();slots=[]
    pi.requires_grad_(False);dyn.requires_grad_(False)
    misses=[0,0]
    refs=[]
    for m,r in selected.items():
        if r['y']:continue
        root=r.get('begin',0)
        for t in starts(r):
            refs.append((int(t>root and bases[m]['y']!=0),int(bases[m]['y']==0),int(t!=root),t,m,r))
    # Unassisted prefixes first. Each actual first action is centred at C, never at the teacher.
    refs.sort(key=lambda v:v[:5])
    for ax in (0,1):
        eps=[.10,.025][ax]
        choices=[];used=set()
        for teacher,easy,later,t,m,r in refs:
            a=r['p'][t];half=min(float(1.-abs(float(a[ax]))),eps)
            if half<eps/4:misses[ax]+=1;continue
            choices.append(((m in used,teacher,easy,later),r,t,half,teacher))
            used.add(m)
        choices.sort(key=lambda z:z[0])
        quota=16 if ax==0 else 8
        if k==0 and ax==0:quota-=1
        if k and mem.get('dirempty',0)>=3 and ax==0:quota=20
        if ax==1:quota=min(8,limit//2-len(slots))
        for _,r,t,half,teacher in choices[:max(0,quota)]:
            slots.append((ax,r,t,half,teacher,False))
            if k==0 and ax==0 and len(slots)==1:slots.append((ax,r,t,half,teacher,True))
    def eval_slots(seq):
        js=[]
        for ax,r,t,h,teacher,repeat in seq:
            for sg in (1.,-1.):
                a=r['p'][t].copy();a[ax]+=sg*h
                if teacher:
                    j=r['j'];lo,hi=j.get('interval',(0,90))
                    kw={v:j[v] for v in ('mask','src','bias') if v in j}
                    kw.update(interval=(lo,min(hi,t)))
                else:kw={}
                js.append(job(r['m'],**kw,fixed=a[None],root=t,axis=ax,diagnostic=True,repeat=repeat))
        if not js:return
        results=run('direction',js)
        x=torch.from_numpy(np.stack([r['x'][t:t+4] for ax,r,t,_,_,_ in seq]))
        first=torch.from_numpy(np.stack([r['p'][t] for ax,r,t,_,_,_ in seq]))
        deriv,pred,err=partials(pi,dyn,x,first)
        for i,(ax,r,t,h,teacher,repeat) in enumerate(seq):
            m=r['m'];p,q=results[i*2:i*2+2]
            keys=keyof(m)
            role='audit' if int(hashlib.sha256('|'.join(map(str,keys)).encode()).hexdigest(),16)%5==0 else 'gate'
            v=dict(k=k,m=m,keys=keys,t=t,axis=ax,ref=r['idx'],plus=p['idx'],minus=q['idx'],role=role,eps=h,
              repeat=repeat,teacher=teacher,hash=windowhash(r,t),pred=float(pred[i]),err=err[i].tolist(),
              P=float(deriv['P'][i,ax]),F=float(deriv['F'][i,ax]),end=[p['y'],q['y']])
            rows.append(v)
            if not all(b['T']>t and np.array_equal(b['x'][:t+1],r['x'][:t+1]) and
                       np.array_equal(b['a'][:t],r['a'][:t]) for b in (p,q)):
                v.update(skip='prefix');continue
            den=float(p['a'][t,ax])-float(q['a'][t,ax])
            if not all(abs(float(b['a'][t,ax]-r['p'][t,ax])-sg*h)<2e-7 and b['a'][t,1-ax]==r['p'][t,1-ax]
                    for b,sg in [(p,1),(q,-1)]) or den<=0:
                v.update(skip='width');continue
            if not all(t in starts(b) for b in (p,q)):
                v.update(skip='early_or_physical',T=[p['T'],q['T']]);continue
            assert all(np.array_equal(b['a'][t+1:],b['p'][t+1:]) for b in (p,q))
            real=state_from_obs(torch.from_numpy(np.stack([b['x'][t+1:t+4] for b in (p,q)])).double())
            val=errors(real,state_from_obs(x[i:i+1,1:].double()).expand(2,-1,-1))[0].tolist()
            v.update(J=val,width=den,D=(val[0]-val[1])/den)
    eval_slots(slots)
    # Replace invalid first candidates using unused slots, including the first equal-condition duplicate.
    new_noise=mem.get('noise')
    if not k and len(rows)>1 and 'D' in rows[0] and 'D' in rows[1] and rows[1]['repeat']:
        new_noise=max(abs(a-b) for a,b in zip(rows[0]['J'],rows[1]['J']))
    while not k and new_noise is None and limit-2*len(rows)>=4:
        avoid={(r['ref'],r['t']) for r in rows if not r['axis']}
        more=next(((0,r,t,min(.1,1-abs(float(r['p'][t,0]))),u) for u,_,_,t,m,r in refs
                    if abs(r['p'][t,0])<=.975 and (r['idx'],t) not in avoid),None)
        if more is None:break
        eval_slots([more+(False,),more+(True,)])
        if all('D' in r for r in rows[-2:]):
            new_noise=max(abs(a-b) for a,b in zip(rows[-1]['J'],rows[-2]['J']))
    bad=[]
    for v in rows:
        if 'D' not in v:continue
        v['threshold']=max(1e-5,5*(new_noise or 0.)/v['width'])
        v['significant']=not v['repeat'] and abs(v['D'])>v['threshold']
        if v['role']=='gate' and v['significant'] and v['D']*v['P']<0 and v['D']*v['F']<0:
            bad.append((v['hash'],v['axis']))
    history=[r for r in mem['window'] if r['k']>=k-3000]+rows
    g={role:[calc(history,i,role) for i in range(2)] for role in ('gate','audit')}
    g.update(noise=new_noise,bad=bad,rows=rows,saturated=misses,fhash=d['hash'],k=k,
        hash=hashlib.sha256(json.dumps(history,allow_nan=False,sort_keys=True).encode()).hexdigest(),
        from_k=max(0,k-3000))
    return g
