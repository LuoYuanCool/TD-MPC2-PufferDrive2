"""C. Evaluate only after the candidate lock. Never expose held-out perturbations to selection."""
from native23 import *
from lock23 import freeze,verify
def main():
    verify()
    for f,h in load('evidence/locked_selection.json').items():assert fp(f)==h
    freeze('evidence/C_code.json',{f:fp(f) for f in ['c23.py','evidence/locked_selection.json']})
    bank=Bank();val=bank.cache
    ds=load('evidence/A.json');w=load('evidence/winners.json')
    cal=load('evidence/calibration.json')
    lookup={(r['map_id'],r['method'],r['rule']):r for r in w if r['primary']}
    jobs=[];meta=[];plans=[];tests=['clean','mix','long','steer','delay','tracking']
    for d in ds:
        m=d['map_id'];b=val[d['auto']];e=d['e'];L=d['L']
        rg=np.random.default_rng([seed+2,m])
        sign=rg.choice([-1,1],2);k=int(rg.integers(len(cal['errors'])));i=int(rg.integers(len(cal['errors'][k])))
        error=np.array(cal['errors'][k][i],'f')
        plans.append(dict(**ident(m),long=cal['amp'][0]*sign[0],steer=cal['amp'][1]*sign[1],wire=cal['maps'][k],frame=i,du=error[0],ds=error[1],fraction=cal['timing']))
        variants=[('A0','full'),('A1','full')]
        if d['focus']:variants+=[(a,v) for mm,a,v in lookup if mm==m]
        for method,rule in variants:
            if method[0]=='A':
                r=val[d[method]];q=e;fallback='';a=r['a'][e:e+L]
            else:
                sel=lookup[m,method,rule];r=val[sel['id']];q=sel['q'];fallback=sel['fallback']
                if not fallback:
                    if method[0]=='B':a=val[d['A'+method[-1]]]['a'][q:e+L]
                    else:a=r['a'][q:q+r['L']]
                else:a=np.empty((0,2),'f')
            j=int(len(a)*cal['timing'])
            for test in tests:
                out=r;position=-1
                if not fallback and test!='clean':
                    ctrl=a.copy()
                    if test in ['long','steer','tracking']:
                        v={'long':[cal['amp'][0]*sign[0],0.],'steer':[0.,cal['amp'][1]*sign[1]],'tracking':error}[test]
                        ctrl[j]=np.clip(ctrl[j]+np.asarray(v,'f'),-1,1);position=q+j
                    if test=='delay':ctrl=np.vstack([b['a'][q],a[:-1]])
                    out=None
                    jobs.append(tape(m,q,ctrl,'mix' if test=='mix' else 'fixed'))
                meta.append((d,method,rule,test,q,len(a),fallback,position,out,r))
    it=iter(bank.run(jobs,'C_tests'))
    rows=[]
    for d,method,rule,test,q,n,fallback,position,r,nom in meta:
        m=d['map_id'];b=val[d['auto']]
        if r is None:r=next(it)
        if not fallback:
            prefix(b,r,q)
            assert not changed(r)[q+n:].any()
            if test=='mix' and method in ['C','R']:assert r['id']==lookup[m,method,rule]['mix']
        elif not eq(b,r):raise RuntimeError('fallback must be autonomous')
        ch=nchange(r);cover=count(r);L=d['L'];ix=np.flatnonzero(changed(r))
        rows.append(dict(**ident(m),L=L,focus=d['focus'],layer=d['layer'],source=d['source'],method=method,rule=rule,test=test,q=q,plan=n,first=int(ix[0]) if len(ix) else -1,cover=cover,changed=ch,remaining=L-cover,y=r['y'],T=r['T'],success=int(yes(r)),acc=int(r['y'] in (1,2)),timeout=int(r['y']==3),strict=int(yes(r) and cover<L and ch<d['changed']),cost=ch if yes(r) else L+1,changed_A1=d['changed'],fallback=fallback,position=position,delivered=int(position>=0 and r['T']>position and nom['T']>position and not np.array_equal(r['a'][position],nom['a'][position])),id=r['id'],hash=r['hash']))
    assert next(it,None) is None
    csvout('test_draws',plans);csvout('heldout',rows)
    bank.report('C_done')
    for a in ('A0','A1','B0','B1','C','R'):
        rr=[r for r in rows if r['method']==a and r['rule']=='full' and r['focus'] and r['L']>6]
        print(a,[(test,sum(r['success'] for r in rr if r['test']==test)) for test in tests])
    freeze('evidence/C_done.json',{f:fp(f) for f in ['tables/test_draws.csv','tables/heldout.csv']})
if __name__=='__main__':main()
