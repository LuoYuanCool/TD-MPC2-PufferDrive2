"""Pilot21 -- numerical reference only. Takes detached real features and a candidate mean head.
No network optimizer, simulator or replay mutation. All inputs are minibatch arrays.
"""
import numpy as np

def logits(a):
    return np.arctanh(np.clip(np.asarray(a,dtype=float),-.999,.999))

def joint(H,W,idx,good,protect,anchor,bad,guard,*,entry_weight=1.,
          old_weight=4.,guard_weight=.25,ridge=.1,max_move=.15,
          radius=.25,max_iter=250,tol=1e-8,skip=None):
    """
    H contains the post-update features including a final constant one.
    W is the proposed two-row mean matrix with appended bias.
    idx: verified entries, good: corresponding action targets.
    protect: current autonomous anchors, anchor/bad: verified actions.
    guard: unsupervised background indices. Ranges may overlap in difficult cases.
    Fit only the two rows of W. Compute in feature span via a small Gram matrix.
    """
    H,W=map(lambda v:np.asarray(v,dtype=float),(H,W))
    assert H.ndim==2 and len(H) and W.shape==(2,H.shape[1])
    assert np.isfinite(H).all() and np.isfinite(W).all() and np.allclose(H[:,-1],1.)
    i,p,b=[np.asarray(v,dtype=int) for v in (idx,protect,guard)]
    for v in (i,p,b):
        assert v.ndim==1 and ((v>=0)&(v<len(H))).all() and len(np.unique(v))==len(v)
    assert min(entry_weight,old_weight,guard_weight)>=0 and min(ridge,max_move,radius)>0
    s=max(1.,np.median(np.linalg.norm(H,axis=1)))
    X=H/s
    G=X@X.T
    u=H@W.T
    want=logits(good).reshape(-1,2)
    a=logits(anchor).reshape(-1,2)
    delta=logits(bad).reshape(-1,2)-a
    d=np.linalg.norm(delta,axis=1)
    assert len(want)==len(i) and len(a)==len(d)==len(p) and np.all(d>1.e-6)
    n=delta/d[:,None]
    offset=np.sum((u[p]-a)*n,axis=1)-.25*d
    target=np.clip(want-u[i],-max_move,max_move)
    if skip is not None:target[:,skip]=0.
    wi=entry_weight/max(1,len(i))
    wp=old_weight/max(1,len(p))
    wb=guard_weight/max(1,len(b))
    # C contains the row coefficients, proposed delta in scaled features is X.T @ C.
    def grad(C):
        z=G@C
        r=ridge*C
        r[i]+=wi*(z[i]-target)
        err=np.maximum(0,offset+(n*z[p]).sum(axis=1))
        r[p]+=wp*n*err[:,None]
        r[b]+=wb*z[b]
        return r
    lips=ridge+wi*np.trace(G[np.ix_(i,i)])+wp*np.trace(G[np.ix_(p,p)])+wb*np.trace(G[np.ix_(b,b)])
    C=Y=np.zeros_like(u)
    q=1.
    for it in range(1,max_iter+1):
        r=grad(Y)
        N=Y-r/lips
        scale=np.sqrt(max(0,np.sum(N*(G@N))))
        N=N*min(1.,radius/max(scale,1.e-14))
        if np.linalg.norm(G@(C-N))<tol:
            C=N
            break
        q2=(1+np.sqrt(1+4*q*q))/2
        Y=N+(q-1)/q2*(N-C)
        C,q=N,q2
    new=W+C.T@X/s
    z=H@new.T-u
    assert np.allclose(z,G@C) and np.linalg.norm((new-W)*s)<=radius+1e-7
    err=np.maximum(0,offset+(n*z[p]).sum(axis=1))
    loss=lambda change,drift,penalty,resid:float((wi*np.sum(change**2)+wb*np.sum(drift**2)+wp*np.sum(penalty**2)+ridge*np.sum(resid**2))/2)
    j0=loss(target,0,np.maximum(0,offset),0)
    j1=loss(z[i]-target,z[b],err,(new-W)*s)
    assert j1<=j0+1e-8 and np.isfinite(new).all()
    return new,dict(it=it,before=j0,after=j1,scale=s,violations=int(np.sum(err>1.e-5)),
                    guard_max=float(np.abs(z[b]).max(initial=0)),norm=float(np.linalg.norm((new-W)*s)))

if __name__=="__main__":
    # Synthetic checks. No empirical claims about driving.
    H=np.array([[1,0,1],[0,1,1],[0,0,1]],float)
    W=np.zeros((2,3))
    def fit(h,w,weight):
        return joint(h,w,[0],[[.75,0]],[1],[[0.,0]],[[.06,0]],[2],old_weight=weight)
    u,a=fit(H,W,0)
    v,b=fit(H,W,4)
    assert (H[1]@v.T)[0]<(H[1]@u.T)[0] and (H[0]@v.T)[0]>0
    # Drift in encoder features alone can push a preexisting anchor toward a failure.
    w=W.copy()
    w[0,0]=.2
    shifted=H.copy()
    shifted[1,0]=.6
    fixed,c=joint(shifted,w,[],[],[1],[[0.,0]],[[.06,0]],[2])
    assert (shifted[1]@fixed.T)[0]<(shifted[1]@w.T)[0]
    # No signal => exact no-op. Identical input with incompatible targets must report slack.
    z,e=joint(H,W,[],[],[],[],[],[0,1])
    assert np.array_equal(z,W)
    same=H.copy()
    same[1]=H[0]
    _,conflict=fit(same,W,4)
    assert conflict['violations'] and conflict['after']>0
    # When no inequality is active compare against a dense ridge solve.
    A,info=joint(H,W,[0],[[.05,-.06]],[],[],[],[1,2],radius=10.)
    X=H/info['scale']
    D=np.diag([1.,.125,.125])
    solution=np.linalg.solve(.1*np.eye(3)+X.T@D@X,X.T@D@logits([[.05,-.06],[0,0],[0,0]]))
    assert np.allclose(A,solution.T/info['scale'],atol=1.e-6)
    print('PASS synthetic: directional protection, encoder drift, no-op, conflict, ridge reference')
