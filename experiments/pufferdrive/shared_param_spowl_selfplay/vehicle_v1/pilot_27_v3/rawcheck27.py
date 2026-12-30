"""Independent from reference operators & training. Replay all valid commands and verify full artifact hashes."""
from metrics27 import *
j=rd(job/'init/ready.json')
sig=np.array(j['sigma']);dr=np.array(j['directions']);rho=.88;sc=np.sqrt(1-rho*rho)
def ar(e):
 for l in range(1,90):e[:,l]=rho*e[:,l-1]+sc*e[:,l]
 return e*sig
def white(x):
 y=x/sig
 y[1:]=(y[1:]-rho*y[:-1])/sc
 return y
def replay(k,r,res):
 folder=job/k/f'{r:03}';done=rd(folder/'done.json')
 for f,h in done['hashes'].items():assert sha(folder/f)==h,(k,r,f)
 data=rd(folder/'round.json')
 assert done['version']==data['version']
 with np.load(folder/'trajectories.npz') as z:x=dict(z)
 ids=x['ids'];t=x['T'];mu=x['mu'];u=x['command'];d=x['direction'];v=x['y'];ix=np.r_[0,t.cumsum()];p=ix[128]
 assert t.shape==(1152,) and t.min()>0 and t.max()<=90 and ix[-1]==len(mu) and p+len(u)==len(mu)
 assert (ids[:128]==data['ids']).all() and np.array_equal(ids[128:],np.repeat(ids[:64],16))
 assert np.array_equal(data['candidates']['origin']['y'],v[:128]) and np.isin(v,[0,1,2,3]).all()
 assert all(np.isfinite(x[y]).all() for y in ('x','mu','command','direction','coef','weights'))
 wmax=0.;start=0;mix=0;eligible=0;ordinary=0
 for i in x['observed']:
    y=mu[ix[i]:ix[i+1]] if i<128 else u[ix[i]-p:ix[i+1]-p]
    assert hashlib.sha256(x['x'][start:start+t[i]].tobytes()+y.tobytes()).hexdigest()==x['hashes'][i]
    start+=t[i]
 assert start==len(x['x'])
 # reconstruct pairs using the keys only, never the arm name
 f=x['family'];ii=x['pair'];mixkeys=[]
 for i,a in enumerate(data['info']):
    m=a['m'];start=16*i;pos=128+start
    assert m==ids[i] and (m in MIX)==a['mix']
    assert x['sign'][start:start+16].tolist()==[1,-1]*8
    hit=(v[pos:pos+16]==0).astype(int)
    assert hit.tolist()==a['successes']
    assert f[start:start+12].tolist()==[20]*4+[21]*8
    assert ii[start:start+12].tolist()==[0,0,1,1,0,0,1,1,2,2,3,3]
    el=a['eligible'];X=m in MIX
    assert el==(m in res and v[i]!=0)
    if el:
        s,c=res[m];assert s==a['c_from']
        gg=np.random.default_rng([1,r,m,24,0,0])
        bb=ar(gg.normal(size=(2,90,2)))+.5*gg.normal(size=(2,1,1))*c.astype(float)
        eligible+=1;mix+=int(X)
    last=24 if el else (23 if not v[i] else 22)
    assert f[start+12:start+16].tolist()==[last]*4
    if last==23:assert np.repeat(np.random.default_rng([1,r,m,25,0,0]).choice(4,2,replace=False),2).tolist()==ii[start+12:start+16].tolist()
    if last==22:assert x['ref'][start+12:start+16].tolist()==[20,20,26,26]
    w=np.ones(16)
    for l in range(16):
        h=l+start;idx=h+128;T=t[idx];sl=slice(ix[idx]-p,ix[idx+1]-p)
        mm=mu[p+sl.start:p+sl.stop];D=d[sl];U=u[sl];g=f[h];i0=ii[h];sign=x['sign'][h]
        if g!=24:
            if l%2==0:
                rng=np.random.default_rng([1,r,m,int(g),int(i0),0]);innovation=ar(rng.normal(size=(1,90,2)))[0]
                alpha=rng.normal()
            assert x['alpha'][h]==sign*alpha and f[h]==f[h-l%2] and i0==ii[h-l%2]
            if g==20:assert not D.any()
            if g in (21,23):assert (D==(2*dr[i0]).astype('f')).all()
            pred=mm+np.float32(sign*alpha)*D+(sign*innovation[:T]).astype('f')
            ordinary+=1
        else:
            assert np.array_equal(D,c[:T]*.5)
            offset=([0.,0.,.5,.25][l-12] if X else 0.)
            assert x['offset'][h]==offset and i0==(l-12)//2
            pred=mm+(sign*bb[i0,:T]+offset*c[:T].astype(float)).astype('f')
            if X:
                z=white(U.astype(float)-mm);v0=white(D);ss=np.vdot(v0,v0);uv=np.vdot(z,v0)
                logs=[np.log(.5)]+[np.log(.25)+(scale*uv-.5*scale**2*ss)/(1+ss) for scale in (1.,.5)]
                w[l]=np.exp(-np.logaddexp.reduce(logs))
        assert np.array_equal(pred,U),(k,r,m,h,l,g,np.abs(pred-U).max())
    weight=x['weights'][start:start+16];wmax=max(wmax,float(np.abs(w-weight).max()))
    assert np.max(np.abs(w-weight))<1e-7
    assert np.allclose((hit-int(v[i]==0))*np.r_[[.75/4]*4,[.25/12]*12]*w,x['coef'][start:start+16],rtol=1e-7,atol=1e-12)
    if a['wide']:
        def residual(jj):
            i1=pos+jj;return u[ix[i1]-p:ix[i1+1]-p]-mu[ix[i1]:ix[i1+1]]
        jj=min(np.flatnonzero(hit),key=lambda j:np.mean((residual(j)/sig)**2))
        assert jj==a['best'];buf=np.zeros((90,2),'f');buf[:t[pos+jj]]=residual(jj)
        res[m]=(r,buf)
    if a['S'] or not v[i]:res.pop(m,None)
 for m,y in zip(ids[:128],data['candidates'][data['selected']['pick']]['y']):
    if y==0:res.pop(m,None)
 return dict(arm=k,r=r,verified_files=len(done['hashes']),frames=len(mu),explore_frames=len(u),trace_rows=len(x['observed']),ordinary=ordinary,
    revisit=4*eligible,mix=4*mix,weight_error=wmax,weight_min=x['weights'].min(),weight_max=x['weights'].max(),u_rows=len(f),done=sha(folder/'done.json'))
if __name__=='__main__':
 end=int(sys.argv[1]);rows=[];proof=job/'proof';proof.mkdir(exist_ok=True)
 for arm in 'AB':
    res={}
    for r in range(1,end+1):
        rows.append(replay(arm,r,res))
        if r%16==0:print(arm,r,flush=True)
 save('trajectory_check',rows,proof)
 print('reconstructed',sum(q['u_rows'] for q in rows),'commands on distinct branch prefixes, max absolute IS error',max(q['weight_error'] for q in rows))