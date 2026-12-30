"""Pilot27 reference math, NumPy / CPU only. No training, simulator, or checkpoint access.
Use the two outputs of path_score for a fixed realized prefix, up to and including terminal.
Network VJP uses score as a detached cotangent for the raw means, gradient ASCENT.
"""
import numpy as np

def path_score(u,mu,d,sigma,rho=.88):
    u,mu,d,sigma=[np.asarray(x,dtype=np.float64) for x in (u,mu,d,sigma)]
    assert mu.ndim==2 and u.shape==mu.shape==d.shape and len(mu)>0
    assert sigma.shape==(u.shape[1],) and np.all(sigma>0) and abs(rho)<1
    s=np.sqrt(1-rho*rho)
    def W(y):
        return np.concatenate((y[:1],(y[1:]-rho*y[:-1])/s),0)/sigma
    r=W(u-mu);b=W(d)
    v=1+np.sum(b*b);q=np.sum(b*r)
    # Constants for the AR base do not depend on the trainable means.
    ll=-.5*(np.sum(r*r)-q*q/v+np.log(v))
    j=(r-b*(q/v))/sigma
    j[1:]/=s
    grad_mu=j.copy()
    grad_mu[:-1]-=rho*j[1:]
    return ll,grad_mu

def group_weights(anchor,S,W):
    """One row per paired rollout. S and W use independent draws. W can be a stratified mixture."""
    S,W=np.asarray(S,float),np.asarray(W,float)
    assert S.ndim==W.ndim==1 and len(S)*len(W)>0
    assert anchor in (0,1) and np.isin(S,[0,1]).all() and np.isin(W,[0,1]).all()
    return (.60+.20*W.mean())*(S-anchor)/len(S),(.20+.20*S.mean())*(W-anchor)/len(W)

def whiten_basis(gram,delta=.10):
    """Given KxK Gram on current clean paths, return transform C. New basis is V @ C."""
    gram=np.asarray(gram,float)
    eig,Q=np.linalg.eigh((gram+gram.T)/2)
    good=eig>max(1.e-12,eig[-1]*1.e-6)
    return delta*Q[:,good]/np.sqrt(eig[good])

def solve_projected(H,old,lam=1.,beta=.10,iterations=1000):
    """H = per-map projected ascent derivatives after basis whitening. Same scaling across rows.
    old = bool vector of currently passing maps. All-zero means no evidence for a step.
    """
    H=np.asarray(H,float);old=np.asarray(old,bool)
    assert H.ndim==2 and H.shape[0]==len(old) and np.isfinite(H).all()
    z=np.zeros(H.shape[1])
    if H.size==0:return z
    rms=np.sqrt(np.sum(H*H)/len(H))
    if rms<=1e-12:return z
    h=H/rms
    a=h.mean(0);G=h[old]
    n=max(len(G),1)
    L=beta+(lam*np.linalg.norm(G,2)**2/n if len(G) else 0.)
    for _ in range(iterations):
        grad=a-beta*z-(lam/n)*G.T@np.minimum(0.,G@z)
        step=z+grad/L
        step/=max(1.,np.linalg.norm(step))
        stop=np.linalg.norm(step-z)<1e-11
        z=step
        if stop:break
    return z

def check():
    rng=np.random.default_rng(271227)
    errors=[]
    for T in [1,7,31,90]:
        for typ in ['near','constant','feedback']:
            sigma=np.array([3.75,.03168156]);rho=.88
            mu=rng.normal(size=(T,2))*sigma
            u=rng.normal(size=(T,2))*sigma
            d=rng.normal(size=(T,2))*sigma
            if typ=='near':d[:]=0
            if typ=='constant':d[:]=d[0]
            ll,g=path_score(u,mu,d,sigma,rho)
            ts=np.arange(T);base=np.kron(rho**abs(ts[:,None]-ts[None]),np.diag(sigma**2))
            vec=d.ravel()
            cov=base+np.outer(vec,vec)
            f=(u-mu).ravel()
            truth=np.linalg.solve(cov,f)
            dense=-.5*(f@truth+np.linalg.slogdet(cov)[1]-np.linalg.slogdet(base)[1])
            s=rng.normal(size=u.shape)*sigma
            h=1e-4
            fd=(path_score(u,mu+h*s,d,sigma,rho)[0]-path_score(u,mu-h*s,d,sigma,rho)[0])/(2*h)
            errors.append([abs(ll-dense),np.max(abs(g.ravel()-truth)),abs((g*s).sum()-fd)])
    assert np.max(errors)<2e-6
    print('12 prefix checks: max absolute errors [log-density up to constant, mean score, directional finite difference]',np.max(errors,0))
    for c in (0,1):
        S,W=group_weights(c,[0,1,1,0],[1,0,0,0])
        assert ((1-2*c)*np.r_[S,W]>=0).all()
        assert not np.any(np.concatenate(group_weights(c,[c,c],[c,c])))
    V=rng.normal(size=(8,3));V[:,2]=V[:,1]*2
    M=V.T@V;C=whiten_basis(M)
    assert C.shape==(3,2) and np.allclose(C.T@M@C,.01*np.eye(2))
    H=np.array([[1.0,.1],[1.,.25],[-.8,.5],[0.,.15]])
    old=[False,False,True,True]
    A=solve_projected(H,old,lam=0)
    B=solve_projected(H,old)
    risk=lambda z:np.mean(np.minimum((H@z)[2:],0.)**2)
    assert risk(B)<risk(A) and 1.e-8<np.linalg.norm(B)<=1+1.e-10
    assert np.all(H[:2]@B>0) and np.allclose(solve_projected(H*0,old),0.)
    assert np.allclose(solve_projected(H,[False]*4),A)
    print('synthetic rows only: A',H@A,'B',H@B,'old downside squared',risk(A),risk(B))
    print('PASS. These tests verify algebra only, not driving gains.')
if __name__=='__main__':check()
