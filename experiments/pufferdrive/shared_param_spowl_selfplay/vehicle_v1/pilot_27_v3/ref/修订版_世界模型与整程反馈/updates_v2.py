"""NumPy reference for Pilot27 revision. Operates on projected derivatives, not on trained models.
H and M are R x d, with d <= 4 in a candidate's own function-whitened basis.
Positive means ascent. One row per map. Only actual all-fail rows are eligible for M.
"""
import numpy as np

def rms_gate(A):
    scale=np.linalg.norm(A)/np.sqrt(max(1,len(A)))
    return A/scale if scale>1e-12 else np.zeros_like(A)

def solve(H,passed,all_failed,M=None,lam=1.,gamma=.5,beta=.10):
    H=np.asarray(H,float)
    old=np.asarray(passed,bool)
    miss=np.asarray(all_failed,bool)
    assert H.ndim==2 and len(old)==len(H)>0 and len(miss)==len(H)
    assert not np.any(old&miss) and np.isfinite(H).all()
    assert np.allclose(H[miss],0,atol=1e-10)
    assert lam>=0 and beta>0 and gamma>=0
    h=rms_gate(H)
    G=h[old]
    utility=h.mean(axis=0)
    if M is not None and miss.any():
        M=np.asarray(M,float)
        assert M.shape==H.shape and np.isfinite(M).all()
        utility=utility+gamma*(miss.sum()/len(miss))*rms_gate(M[miss]).mean(axis=0)
    z=np.zeros(H.shape[1])
    if not z.size:return z
    n=max(1,len(G))
    L=beta+(lam*np.linalg.norm(G,2)**2/n if len(G) else 0.)
    for _ in range(3000):
        grad=utility-beta*z-lam/n*G.T@np.minimum(G@z,0)
        new=z+grad/L
        new/=max(np.linalg.norm(new),1.)
        if np.linalg.norm(new-z)<1e-11:return new
        z=new
    return z

def match(z_ref,z_test,eta_ref,eta_test):
    """Same function metric, possibly different bases. Only shrink, never expand."""
    ra=eta_ref*np.linalg.norm(z_ref)
    rb=eta_test*np.linalg.norm(z_test)
    if min(ra,rb)<=1e-12:return None
    return (min(ra,rb)*z_ref/np.linalg.norm(z_ref),min(ra,rb)*z_test/np.linalg.norm(z_test))

def delta(anchor,after):
    a,b=np.asarray(anchor),np.asarray(after)
    assert a.shape==b.shape and np.isin(a,[0,1,2,3]).all() and np.isin(b,[0,1,2,3]).all()
    return np.array([int((b==0).sum())-int((a==0).sum()),int(np.isin(b,[1,2]).sum())-int(np.isin(a,[1,2]).sum())])

def choose(anchor,candidates):
    """Each row is (name, terminal array, observed control RMS, positive trajectory derivative).
    'G' denotes the trajectory-only proposal. 'GM' adds model feedback. Origin always available.
    """
    best=(0,0,0,0.,0)
    choice='origin'
    for name,y,rms,ascent in candidates:
        assert np.isfinite(rms) and rms>=0.
        ds,di=delta(anchor,y)
        if ds<0 or di>0 or rms==0:continue
        if ds==di==0 and not (name.startswith('G_') and ascent):continue
        key=(ds,-di,1,-rms,int(name.startswith('G_')))
        if key>best:choice,best=name,key
    return choice

def test():
    H=np.array([[1.,.1],[1.,.25],[-.8,.5],[0.,.15],[0.,0.]])
    M=np.zeros_like(H)
    M[4]=[0.,2.]
    old=[0,0,1,1,0];miss=[0,0,0,0,1]
    za=solve(H,old,miss,M,lam=0)
    zb=solve(H,old,miss,M,lam=1)
    zg=solve(H,old,miss)
    assert not np.allclose(zg,zb)
    assert np.linalg.norm(zb)<=1+1e-10
    assert np.minimum(H[2:4]@za,0)@np.minimum(H[2:4]@za,0)>np.linalg.norm(np.minimum(H[2:4]@zb,0))**2
    zero=0*H
    assert np.allclose(solve(zero,old,miss),0)
    assert np.linalg.norm(solve(zero,old,miss,M))>0
    assert np.allclose(solve(H,old,miss,M*0),zg)
    x,y=match(za,zb,.25,1.)
    assert np.isclose(np.linalg.norm(x),np.linalg.norm(y)) and np.linalg.norm(y)<=.25+1e-10
    assert match(zero[0],zb,1.,1.) is None
    base=[3,3,3,3,0,0]
    assert choose(base,[('GM_1',[0,1,1,1,0,0],1.,True)])=='origin'
    assert choose(base,[('GM_1',base,1.,True)])=='origin'
    assert choose(base,[('G_q',base,.25,True),('GM_1',[0,3,3,3,0,0],1.,False)])=='GM_1'
    assert choose(base,[('G_q',base,.25,True),('G_1',base,1.,True)])=='G_q'
    print('PASS: fallback eligibility, zero signal, old downside, matched length and aggregate selection. Synthetic only.')

if __name__=='__main__':test()
