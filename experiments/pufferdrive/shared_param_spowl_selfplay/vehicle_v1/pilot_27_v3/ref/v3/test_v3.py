"""Small counterexamples and analytic checks. Run with python -B test_v3.py."""
import numpy as np,math
from updates_v3 import variants,unique_networks,choose,residual_score,coefficients,tapes
H=np.array([[1.,0.],[0.,1.],[0.,0.],[0.,0.]])
M=np.array([[0.,0.],[0.,0.],[-1.,0.],[-1.,0.]])
old=[False,True,False,False];F=[False,False,True,True]
def angle(a,b):
    return np.degrees(np.arccos(np.clip(a@b/np.linalg.norm(a)/np.linalg.norm(b),-1.,1.)))
z,meta=variants(H,old,F,M,2)
beta=angle(z['G'],z['GM'])
print('Same rank test',z['G'],z['GM'],beta)
assert abs(beta-28.67505006)<1e-6
tiny,met=variants(H,old,F,M*1e-8,2)
print('Tiny M, effective gamma, degrees',met['gamma_eff'],angle(tiny['G'],tiny['GM']))
assert angle(tiny['G'],tiny['GM'])<.01
empty,_=variants(H*0,old,F,M,0)
assert np.linalg.norm(empty['G'])==0 and np.linalg.norm(empty['GM'])>0
def groups(z):return unique_networks(np.zeros(2,'f'),np.eye(2),z)
assert len(groups(z))==5 and len(groups(dict(G=z['G'],GM=z['G'])))==3
assert len(groups(dict(G=z['G'],GM=z['G']*.25)))==4
assert len(unique_networks(np.ones(2,'f'),1e-12*np.eye(2),z))==1
assert np.allclose(z['G'],z['aug_no_M'])
def test(a,c,correct):
    result,details=choose(a,c)
    assert result==correct,(result,correct,details)
o=('origin',0.)
test([3,3,3,3],[('GM',1,[0,1,1,1],.4,1)],o)
test([0,3],[('G',1,[0,3],.4,1),('G',.25,[3,3],.2,1)],o)
test([0,1],[('G',.25,[1,0],.1,1)],o)
test([3,1],[('G',.25,[1,3],.1,1)],o)
test([0,1],[('G',.25,[0,1],.1,1)],('G',.25))
test([0,1],[('GM',.25,[0,1],.1,1),('G',.25,[0,1],.1,0)],o)
test([0,1,3],[('GM',1,[1,0,0],.1,1),('G',1,[0,1,0],.4,1)],('G',1))
test([0,1,3],[('GM',1,[1,0,0],.1,1)],('GM',1))
test([1,3],[('GM',.25,[3,3],.1,1)],('GM',.25))
test([3,1,3],[('G',1,[3,1,0],.1,1),('GM',1,[1,0,0],.3,1)],('GM',1))
assert coefficients(0,[0]*4,[0]*8,[0]*4,[1]*4).sum()==0
assert np.isclose(coefficients(0,[1]*4,[1]*8,[1]*4,[1]*4).sum(),1)
rng=np.random.default_rng(273)
errs=[]
for T in [1,7,31,90]:
    s=np.array([3.75,.03168]);rho=.88
    mu=rng.normal(size=(T,2))*s;c=rng.normal(size=mu.shape)*s
    if T>=7:c[-2:]=0
    v=c.ravel()
    cov=np.kron(rho**np.abs(np.subtract.outer(np.arange(T),np.arange(T))),np.diag(s*s))+.25*np.outer(v,v)
    for tape in tapes(c,s,T):
        u=mu+tape
        weight,g=residual_score(u,mu,c,s)
        assert 0<=weight<=2+1e-8
        d=tape.ravel()
        dense=np.linalg.solve(cov,d)
        def lp(k):return -.5*(d-k*v)@np.linalg.solve(cov,d-k*v)
        ell=lp(0)
        ref=1/(.5+.25*np.exp(lp(.5)-ell)+.25*np.exp(lp(.25)-ell))
        errs.append((abs(weight-ref),np.max(abs(g.ravel()-dense))))
print('Max errors on 16 prefixes [weight, score]',np.max(errs,0))
assert np.max(errs)<1e-6
# Single-state normal example. Compare integrated mixture gradient with true centered derivative.
sigma=.02;sd=np.hypot(.5,sigma)
def dP(center,sd):
    phi=lambda x:np.exp(-.5*x*x)/np.sqrt(2*np.pi)
    return (phi((.9-center)/sd)-phi((1.1-center)/sd))/sd
for mu in [.5,.57]:
    nodes,w=np.polynomial.legendre.leggauss(96);x=nodes*.1+1.
    pdf=lambda m:np.exp(-.5*((x-m)/sd)**2)/(np.sqrt(2*np.pi)*sd)
    q=.5*pdf(mu)+.25*pdf(mu+.5)+.25*pdf(mu+.25)
    score=np.array([np.prod(residual_score([[t]],[[mu]],[[1.]],np.array([sigma]))[0])*residual_score([[t]],[[mu]],[[1.]],np.array([sigma]))[1][0,0] for t in x])
    mc=.1*w@(q*score)
    true=dP(mu,sd)
    biased=(dP(mu+.5,sigma)+dP(mu+.25,sigma))/2
    print('Case',mu,'previous derivative',biased,'corrected derivative',mc,'theory',true)
    assert abs(mc-true)<1e-10 and true>0
print('PASS. No trained network or performance evidence in these tests.')
