from solve27 import *

def tags(name,eta):return name+('1' if eta==1 else 'q')
def subs(base,y,F):
 d={}
 for name,ix in [('main',slice(0,64)),('extra',slice(64,None)),('all',slice(None))]:
    a=np.array(base)[ix];b=np.array(y)[ix]
    d[name]=dict(**v3.transitions(a,b,np.r_[F,np.zeros(64,bool)][ix]),matrix=np.bincount(4*a+b,minlength=16).reshape(4,4))
 return d
def equal(x,y):return x.keys()==y.keys() and all(x[k].numpy().tobytes()==y[k].numpy().tobytes() for k in x)
def labels(rows):return [(x['m'],x['y'],x['T']) for x in rows]

class Trial:
 def __init__(self,o,fleet,p,r,arm,folder,ids,starts,sol):
    self.o=o;self.fleet=fleet;self.p=p;self.r=r;self.arm=arm;self.dir=folder;self.ids=ids
    self.starts=starts;self.base=score(starts);self.F=sol['log']['F'];self.ff=np.r_[self.F,np.zeros(64,bool)]
    self.x=o.tensor(np.vstack([a['x'] for a in starts]))
    self.orig=o.actions(self.x,o.parent)
    self.states={'origin':o.parent};self.paths={'origin':p};self.res={'origin':starts}
    self.log={'origin':dict(hash=digest(o.parent),rms=0.,pred=0.,shared='origin',y=self.base,T=[x['T'] for x in starts])}
 def add(self,tag,sol,z,eta=1.,shadow=False):
    step=sol['step'](z*eta);st=self.o.candidate(step)
    h=digest(st);same=next((n for n,u in self.states.items() if self.log[n]['hash']==h and equal(st,u)),None)
    if same is not None:
        rms=self.log[same]['rms'];rows=self.res[same];path=self.paths[same]
    else:
        rms,_=direction(self.o,self.x,st,self.orig)
        path=self.dir/(tag+'.pt')
        assert snap(path,st,self.r,self.arm)==h
        rows=self.fleet.clean(path,self.ids,'hash','shadow_select' if shadow else 'candidate')
    yy=score(rows);delta=vec([st[n] for n in self.o.names]).to(self.o.dev)-self.o.theta
    err=norm(delta.double()-step)
    assert torch.equal(delta,(self.o.theta.double()+step).float()-self.o.theta)
    self.states[tag]=st;self.paths[tag]=path;self.res[tag]=rows
    self.log[tag]=dict(hash=h,y=yy,T=[x['T'] for x in rows],rms=rms,pred=sol['log']['H'].mean(0)@z*eta,
         shared=same or tag,actual=[norm(delta[:self.o.ec]),norm(delta[self.o.ec:])],roundoff=err,
         proposed=norm(step),stats=subs(self.base,yy,self.F))
 def select(self,sets):
    prop=[];lookup={}
    for label,source in sets:
        for eta in (1.,.25):
            n=tags(label,eta);q=self.log[n]
            prop.append((source,eta,q['y'],q['rms'],q['pred']))
            lookup[source,eta]=n
    win,report=v3.choose(self.base,prop,self.ff)
    return lookup.get(win,'origin'),report
 def run(self,sol):
    for k in ['G','GM']:
        for e in [1.,.25]:self.add(tags(k,e),sol,sol['z'][k],e)
    g=self.select([('G','G')])[0];m=self.select([('GM','GM')])[0]
    pick,details=self.select([('G','G'),('GM','GM')])
    for a in details:self.log[tags(a['source'],a['eta'])]['reason']=a['reason']
    self.pick=pick;self.g=g;self.gm=m
    return dict(pick=pick,G_only=g,GM_only=m,stats=subs(self.base,self.log[pick]['y'],self.F),
        vsG=subs(self.log[g]['y'],self.log[pick]['y'],self.F & (np.array(self.log[g]['y'][:64])!=0)),
        model_exclusive=pick.startswith('GM') and self.log[pick]['shared']==pick)

 def verify(self):
    # Load the exported bytes in independent worker processes and repeat from native starts.
    dst=self.dir/'actor.pt';choice=self.pick
    st=self.states[choice];d=snap(dst,st,self.r,self.arm)
    assert equal(get(dst)['model'],st)
    if choice=='origin':assert equal(st,self.o.parent)
    else:assert min(self.log[choice]['actual'])>0 and self.log[choice]['rms']>0
    if choice!='origin' or self.r==1:
        rows=self.fleet.clean(dst,self.ids,'hash','export_verify')
        assert labels(rows)==labels(self.res[choice])
        assert all(x['trace']==y['trace'] for x,y in zip(rows,self.res[choice]))
    if self.r==1:
        name=next(n for n,a in self.log.items() if n!='origin' and a['rms']>0)
        state=self.states[name];self.o.act.load_state_dict(state);assert digest(self.o.act.export())==self.log[name]['hash']
        self.o.act.load_state_dict(self.o.parent);assert equal(self.o.act.export(),self.o.parent)
        if choice=='origin':
            path=self.dir/'test_export.pt';snap(path,state,1,self.arm)
            assert labels(self.fleet.clean(path,self.ids,'hash','technical'))==labels(self.res[name])
        check=self.fleet.clean(self.p,self.ids[::-1],'hash','technical')[::-1]
        assert [x['trace'] for x in check]==[x['trace'] for x in self.starts]
    return d

def independent(t):
    rows=[];ids=[i for i,x in enumerate(t.starts[:64]) if x['y']==0]
    if not ids:return []
    jobs=[j for i in ids for j in draw(t.ids[i],t.r,0,rep=101)]
    data=t.fleet.run(t.p,jobs,'sample','risk_check')
    br=[scored(t.starts[i],data[j*16:j*16+16])[0] for j,i in enumerate(ids)]
    K,_,_=t.o.real(data,br)
    for name in dict.fromkeys([t.g,t.gm,t.pick]):
        after=t.o.actions(t.x,t.states[name])
        parts=(after-t.orig).square().split([x['T'] for x in t.starts])
        du=vec([t.states[name][n] for n in t.o.names]).to(K.device)-t.o.theta
        delta=(K@du).tolist()
        for j,i in enumerate(ids):
            rows.append(dict(m=t.ids[i],name=name,chosen=name==t.pick,y=t.log[name]['y'][i],
                signal=delta[j],fail_rate=1-(br[j]['S']+br[j]['W'])/16,rms=float(parts[i].mean().sqrt())))
    return rows

def shadows(t,o,r,lam,sol,G,stop,info,prior):
    det=prepare(o,r,t.starts[:64],info,G,stop,prior,lam)
    modes={'G':t.g,'GM':t.gm,'actual':t.pick,'origin':'origin'}
    for name,side,k in [('NoM',sol,'aug_no_M'),('Stop',det,'GM')]:
        for e in [1.,.25]:t.add(tags(name,e),side,side['z'][k],e,True)
        pick,logs=t.select([(name,'GM')]);modes[name]=pick
        for q in logs:t.log[tags(name,q['eta'])]['reason']=q['reason']
    matches={}
    if lam:
        for k in ['G','GM']:
            chosen=modes[k];e=.25 if chosen.endswith('q') else 1.
            both=v3.v2.match(sol['bare'][k],sol['z'][k],e,e)
            if both is None:
                matches[k]=dict(zero=True);continue
            keys=['A_match_'+k,'B_match_'+k]
            for name,z in zip(keys,both):
                t.add(name,sol,z,1.,True);modes[name]=name
            a,b=[t.log[n]['rms'] for n in keys];rel=abs(a-b)/max(min(a,b),1e-20)
            matches[k]=dict(zero=False,eligible=chosen!='origin',eta=e,length=np.linalg.norm(both[0]),
                rms=[a,b],rel=rel,matched=rel<=.05 and min(a,b)>0)
    locked=dict(modes=modes,hashes={k:t.log[n]['hash'] for k,n in modes.items()},matches=matches)
    write(t.dir/'shadow_lock.json',locked)
    risk=independent(t);ys={}
    for name in dict.fromkeys(modes.values()):
        q=t.log[name]['shared']
        if q not in ys:ys[q]=score(t.fleet.clean(t.paths[q],audit,'short','shadow_audit'))
    return dict(**locked,risk=risk,stop=det['log'],audit={k:ys[t.log[n]['shared']] for k,n in modes.items()})
