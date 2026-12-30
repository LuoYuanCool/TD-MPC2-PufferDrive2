from gradient27 import *

def orthogonal(gram):
 k=len(gram)-1
 C=v3.op.whiten_basis(gram[:k,:k]) if k else np.zeros((0,0))
 B=np.vstack((C,np.zeros(C.shape[1])))
 t=np.eye(k+1)[:,-1];t=t-B@(B.T@gram@t/.01)
 t=t-B@(B.T@gram@t/.01)
 d=t@gram@t
 if d>max(1e-12,1e-6*np.linalg.eigvalsh(gram)[-1]):B=np.column_stack([B,t*.1/np.sqrt(d)])
 assert np.allclose(B.T@gram@B,np.eye(B.shape[1])*.01,atol=1e-8)
 return B,C.shape[1]

def prepare(o,r,bases,info,G,M,prior,lam):
 groups={k:[j for j,a in enumerate(info) if a['group']==k] for k in 'NRK'}
 F=np.array([a['F'] for a in info]);K=np.array([a['K'] for a in info])
 assert not G[F].any() and not M[~F].any()
 cols=torch.stack([G[ix].mean(0) for ix in groups.values() if ix]) if any(groups.values()) else G[:0]
 model=M[F].mean(0) if F.any() else M[0]*0
 moment=torch.stack([cols.square().mean(0),model.square()])
 moment=.95*prior+.05*moment
 denom=(moment/(1-.95**r)).sqrt()+1.e-8
 V=torch.cat([cols/denom[0],model[None]/denom[1]],0)
 lengths=V.norm(dim=1);V=V/lengths[:,None].clamp_min(1.e-30)
 gram=o.metric(bases,V)
 B,rg=orthogonal(gram)
 U=V.double().T@torch.as_tensor(B,device=o.dev)
 def project(t):return (t.double()@U).cpu().numpy()
 H0=project(G);M0=project(M)
 z,meta=v3.variants(H0,K,F,M0,rg,lam=lam);alt=v3.variants(H0,K,F,M0,rg,lam=0.)[0]
 assert all(np.isfinite(x).all() and np.linalg.norm(x)<=1.0000001 for x in z.values())
 def step(t):return U@torch.as_tensor(t,device=o.dev)
 def describe(t):return dict(z=t,norm=np.linalg.norm(t),real=H0.mean(0)@t,
    harm=int(((H0@t<0)&K).sum()),downside=float(np.mean(np.minimum(H0[K]@t,0)**2)) if K.any() else 0.)
 log=dict(groups={k:len(v) for k,v in groups.items()},K=K,F=F,H=H0,M=M0,G=stats(G),model=stats(M),
      rankG=rg,rankGM=U.size(1),gram=gram,B=B,pred={k:describe(t) for k,t in z.items()},
      no_lambda={k:describe(t) for k,t in alt.items()},raw_norm=torch.cat([cols.norm(dim=1),model.norm()[None]]).tolist(),
      adjusted=lengths.tolist(),pre_moment=prior.norm(dim=1).tolist(),post_moment=moment.norm(dim=1).tolist(),
      zeroH=(np.linalg.norm(H0,axis=1)==0),model_real_angle=angle(G.sum(0),M.sum(0)),
      H_rms=np.linalg.norm(H0)/8,**meta)
 return dict(log=log,U=U,z=z,bare=alt,step=step,project=project,prior=moment)

def map_influence(sol,parts,info,G,lam):
 # Remove terms in the fixed basis. These are direction diagnostics, never submissions.
 z=sol['z'];log=sol['log'];h=log['H'];K=log['K'];F=log['F'];pr=sol['project']
 effects={};raw=log['G']['rows']
 for i,a in enumerate(info):
    a.update(g=raw[i],mg=log['model']['rows'][i],H=h[i],M=log['M'][i],zeroH=log['zeroH'][i])
 for label in ['N','R','K','S','W','reference','residual','importance']:
    q=np.zeros_like(h)
    if label in ('N','R','K'):
        ix=[i for i,a in enumerate(info) if a['group']==label];q[ix]=h[ix]
    else:
        part=parts.get(dict(S='S',W='S',reference='extra',residual='extra',importance='is')[label],{})
        ix=[i for i in part if label not in ('reference','residual') or
            (label=='reference' and not info[i]['K'] and not info[i]['eligible']) or (label=='residual' and info[i]['eligible'])]
        if ix:q[ix]=pr(torch.stack([part[i] for i in ix]))
        if label=='W':q=h-q
    zz=v3.variants(h-q,K,F,log['M'],log['rankG'],lam=lam)[0]
    effects[label]=dict(rows=int((np.linalg.norm(q,axis=1)>0).sum()),H=q,G=np.linalg.norm(zz['G']-z['G']),
      GM=np.linalg.norm(zz['GM']-z['GM']))
 log['effects']=effects

def first_check(o,bases,data,G,sol):
    # Differentiate the actual frozen trajectory density in parameter space.
    j=next(i for i in range(64) if G[i].norm()>0)
    t=next(b for b in data[16*j:16*j+16] if b['coef']!=0)
    idx=t['j'];a=copy.deepcopy(o.act).cpu().double();x=torch.tensor(t['x'],dtype=torch.float64)
    d=t['d'];u=t['u'];c=t['coef']
    theta=vec(a.parameters()).detach()
    def lp(b):
        v=functional_call(a,o.unpack(b),(x,))
        return v3.op.path_score(u,v.detach().numpy(),d,sig)
    value,ds=lp(theta)
    pred=a(x)
    grad=vec(torch.autograd.grad(pred,tuple(a.parameters()),torch.from_numpy(ds)*c))
    exact=norm(grad);unit=grad/grad.norm()
    fd=[]
    for e in (1e-5,1e-6,1e-7,1e-8):
        z=(lp(theta+unit*e)[0]-lp(theta-unit*e)[0])*c/(2*e)
        fd.append([e,z,abs(z/norm(grad)-1)])
    assert min(v[2] for v in fd)<.005
    # Check the CPU recomputation on a complete prefix in the deployment GEMM shape.
    cpu=a.float();x=x.float()
    with torch.no_grad():
        mu=torch.cat([cpu(q) for q in torch.cat([x,torch.zeros((-len(x)%32,1126))]).split(32)])[:len(x)]
        assert np.array_equal(mu.numpy(),t['mu'])
    # JVP / VJP duality on a real parameter displacement
    v=sol['U'][:,0].float()
    xx=o.tensor(t['x']);grad=o.vjp(o.act(xx),o.tensor(ds))
    jvp=float((o.jac(xx,[v]).squeeze(-1)*o.tensor(ds)).sum());vjp=float(grad@v)
    assert np.isclose(jvp,vjp,rtol=.003,atol=.0001),(jvp,vjp)
    return dict(map=t['m'],branch=idx,fd_target=exact,fd=fd,jvp=jvp,vjp=vjp,cpu_max=0)

def direction(o,x,st,orig):
 a=o.actions(x,st)
 return float(((a-orig)**2).mean().sqrt()),a

def compare(o,sol,x,lam):
    alt=sol['bare'];z=sol['z'];step=sol['step'];out={}
    for tag,first,second in [('G_GM',z['G'],z['GM']),('G_cost',z['G'],alt['G']),('GM_cost',z['GM'],alt['GM']),('gamma',z['GM'],z['aug_no_M'])]:
        u,v=step(first),step(second)
        rms=0. if torch.equal(u,v) else float((o.actions(x,o.candidate(u))-o.actions(x,o.candidate(v))).square().mean().sqrt())
        out[tag]=dict(parameter=norm(u-v),angle=angle(u,v),rms=rms,actual_different=digest(o.candidate(u))!=digest(o.candidate(v)))
    return out
