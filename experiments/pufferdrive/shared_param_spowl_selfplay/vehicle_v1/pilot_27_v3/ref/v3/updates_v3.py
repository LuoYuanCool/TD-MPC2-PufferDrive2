"""Pilot27 v3 reference operators. CPU/NumPy only. Inputs are realized prefix commands,
projected per-map derivatives and first terminal labels. There is no simulator or optimizer here.
The previous revisions are imported for their fixed-trajectory score and projected optimizer.
"""
import numpy as np
import importlib.util
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
def _module(name,p):
    s=importlib.util.spec_from_file_location(name,p)
    m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
    return m
op=_module('op27',ROOT/'operator27.py')
v2=_module('update27v2',ROOT/'修订版_世界模型与整程反馈'/'updates_v2.py')

def tapes(c,sigma,seed,rho=.88,mix=True):
    """c has shape [90,2], padded with zeros after the stored success. Fixed before draws.
    Return FOUR pre-tanh perturbation tapes, paired innovations with the requested means.
    """
    c=np.asarray(c,float);sigma=np.asarray(sigma,float)
    assert c.ndim==2 and len(c) and sigma.shape==(c.shape[1],) and (sigma>0).all()
    gen=np.random.default_rng(seed)
    e=gen.standard_normal((2,*c.shape))
    for k in range(1,len(c)):
        e[:,k]=rho*e[:,k-1]+np.sqrt(1-rho*rho)*e[:,k]
    v=e*sigma+.5*gen.standard_normal((2,1,1))*c
    return np.stack([v[0],-v[0],v[1]+(.5 if mix else 0.)*c,-v[1]+(.25 if mix else 0.)*c])

def residual_score(u,mu,c,sigma,rho=.88,mix=True):
    """One valid prefix. Score ONLY the centered law with rank-one direction .5*c.
    Do not differentiate the sampling weights, the saved commands or the residual tape.
    """
    c=np.asarray(c,float)
    assert np.shape(c)==np.shape(u)==np.shape(mu)
    def lp(k):
        return op.path_score(np.asarray(u)-k*c,mu,.5*c,sigma,rho)
    p0,grad=lp(0.)
    if not mix:return 1.,grad
    logs=np.array([np.log(.5)+p0,np.log(.25)+lp(.5)[0],np.log(.25)+lp(.25)[0]])
    weight=np.exp(p0-np.logaddexp.reduce(logs))
    assert 0.<=weight<=2.+1e-8
    return float(weight),grad

def coefficients(y0,near,wide_base,extra,weights):
    """Labels are binary success indicators, not terminal codes. ASCENT VJP weights."""
    all_y=np.r_[near,wide_base,extra]
    assert y0 in [0,1] and np.isin(all_y,[0,1]).all()
    assert [len(near),len(wide_base),len(extra),len(weights)]==[4,8,4,4]
    w=np.asarray(weights,float)
    assert (w>=0.).all() and (w<=2.+1e-8).all()
    return (all_y.astype(float)-y0)*np.r_[np.repeat(.75/4,4),np.repeat(.25/12,8),.25*w/12]

def variants(H,passed,allfail,M,rank_g,lam=1.,gamma=.5,m_floor=1e-4):
    """Columns 0:rank_g span G. Remaining columns orthogonally extend G in the
    local function metric. H and M use the same augmented basis. Gamma-zero is a shadow.
    M is still projected and solved when rank_g == H.shape[1]. Empty G is supported.
    """
    H=np.asarray(H,float);M=np.asarray(M,float);f=np.asarray(allfail,bool)
    assert H.shape==M.shape and 0<=rank_g<=H.shape[1] and np.isfinite(M).all()
    assert m_floor>0 and len(H)>0
    q0=v2.solve(H[:,:rank_g],passed,f,lam=lam)
    G=np.pad(q0,(0,H.shape[1]-rank_g))
    mass=np.linalg.norm(M[f])/np.sqrt(f.sum()) if f.any() else 0.
    gamma_eff=gamma*min(1.,mass/m_floor)
    null=v2.solve(H,passed,f,M,lam=lam,gamma=0.)
    GM=v2.solve(H,passed,f,M,lam=lam,gamma=gamma_eff)
    return {'G':G,'GM':GM,'aug_no_M':null},{'pre_rms':mass,'gamma_eff':gamma_eff}

def unique_networks(parent,basis,z_by_source):
    """Small-vector example. Round after combining deltas, then compare the actual
    inference tensors byte-for-byte. Origin can be a duplicate. Keep ALL source keys.
    """
    p=np.asarray(parent);U=np.asarray(basis)
    assert p.dtype.kind=='f' and p.ndim==1 and U.shape[0]==len(p)
    groups=[(p.copy(),['origin'])]
    for name in ('G','GM'):
        for eta in (1.,.25):
            new=np.asarray(p.astype(float)+eta*(U@z_by_source[name]),dtype=p.dtype)
            assert np.isfinite(new).all()
            for prev,tags in groups:
                if prev.tobytes()==new.tobytes():
                    tags.append((name,eta));break
            else:groups.append((new,[(name,eta)]))
    return groups

def transitions(base,y,F=None):
    a=np.asarray(base);b=np.asarray(y)
    assert a.shape==b.shape and a.ndim==1 and np.isin(np.r_[a,b],[0,1,2,3]).all()
    old=a==0;win=b==0
    ia=np.isin(a,[1,2]);ib=np.isin(b,[1,2])
    f=np.zeros(len(a),bool) if F is None else np.asarray(F,bool)
    assert f.shape==a.shape and not (f&old).any()
    n=lambda v:int(np.count_nonzero(v))
    return dict(net=n(win)-n(old),inc=n(ib)-n(ia),gain=n(win&~old),lost=n(old&~win),
                old_inc=n(old&ib),old_timeout=n(old&(b==3)),new_inc=n(ib&~ia),cleared=n(ia&~ib),
                F_gain=n(f&win),F_timeout_inc=n(f&(a==3)&ib),collision=n(b==1)-n(a==1),
                offroad=n(b==2)-n(a==2),timeout=n(b==3)-n(a==3))

def choose(base,proposals,F=None):
    """[(source, eta, codes, action_rms_on_shared_states, predicted_G_gain), ...].
    Evaluate terminal outcomes once per network, then expand back to all source tags.
    """
    best=None;choice=('origin',0.);records=[]
    for source,eta,y,rms,ascent in proposals:
        assert source in ('G','GM') and eta in (.25,1.) and rms>=0
        assert np.isfinite(rms) and np.isfinite(ascent)
        m=transitions(base,y,F);reason='eligible'
        if rms==0:reason='no_action_change'
        elif m['net']<0:reason='success_down'
        elif m['inc']>0:reason='incidents_up'
        elif m['net']==0 and m['inc']==0:
            if source!='G' or eta!=.25 or ascent<=0:reason='tie_not_G_quarter_ascent'
            elif m['old_inc']>0:reason='tie_old_to_incident'
            elif m['new_inc']>0:reason='tie_any_new_incident'
        key=(m['net'],-m['inc'],-m['new_inc'],-m['old_inc'],-m['F_timeout_inc'],
             -m['lost'],-rms,source=='G',-eta)
        if reason=='eligible' and (best is None or key>best):
            best=key;choice=(source,eta)
        records.append(dict(source=source,eta=eta,reason=reason,**m))
    return choice,records
