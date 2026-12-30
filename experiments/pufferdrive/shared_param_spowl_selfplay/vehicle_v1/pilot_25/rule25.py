"""Pilot25 policy proposals. Real Adam first, no writes to optimizer state in any comparison."""
from base25 import *
from policy_rule import band_error,distance_to_band,pseudo_huber1,limits
from torch.nn import functional as F
from torch.func import functional_call
from proof import flat
import math
def unit(t):return t/t.norm().clamp_min(1e-12)
def sd(raw,m):return (m.log_std_min+.5*m.log_std_dif*(raw[:,2:].tanh()+1)).exp()
def maskrows(v):
    v=v.clone();v[-2:]=0;v[-1028:-4]=0
    return v
def avg(x,w):
    return (x*w).sum(-1)/w.sum(-1).clamp_min(1)
def grouped(v,mask):
    a=avg(v[:64].reshape(8,8),mask[:64].reshape(8,8))
    b=avg(v[64:128].reshape(16,4),mask[64:128].reshape(16,4))
    return torch.cat((a,b))
def prepare(o,k):
    j=k%1000//16
    p=o.seqdata['batches'][j]
    maps=[d['map_id'] for d in p['items']]
    g=p['watch'][:16];side=[i for i,m in enumerate(p['watch'][16:]) if m not in o.row.get('keep_maps',[])][:8]
    w=[p['watch'][16+i] for i in side]
    assert len(set(maps+g+w))==32 and set(w).isdisjoint(o.row.get('keep_maps',[]))
    assert set(maps+g+w).isdisjoint(o.exclude)
    ids=list(range(128))+[128+4*i+u for i in side for u in range(4)]
    x,y,mask=[p[n][ids].to(o.ag.device) for n in ('x','y','mask')]
    o.x=torch.cat((x,o.bg));o.y=y;o.mask=mask
    o.items=p['items'];o.guardmaps=g+w
    o.gen=torch.Generator(device=o.ag.device).manual_seed(20261225*1000000+k)
    o.noise=torch.randn((len(o.x),2),device=o.ag.device,generator=o.gen)
    o.roles=torch.tensor([r['role']=='N' for r in o.items]+[False]*16,device=x.device)
    o.weights=y.new_tensor([r['weight'] for r in o.items]+[1.]*16)
    o.row.update(teacher=maps,slot_index=j,watch=o.guardmaps,roles=[r['origin'] for r in o.items],version=o.meta['version'],assist=sum(d['assist'] for d in o.items))
    assert p['mask'][:64].view(8,8).any(1).all()
    assert o.seqdata['k']==k//1000*1000 and maps==o.seqdata['plan'][j]
def encode(o):
    with torch.no_grad():
        return o.ag.model.encode(o.x,None).detach()
def init(o):
    o.net=o.ag.model._pi
    o.param_info=[(n,p.shape,p.numel()) for n,p in o.net.named_parameters()]
    assert o.param_info[-2][1]==(4,512) and o.param_info[-1][1]==(4,)
    assert not any(isinstance(m,torch.nn.Dropout) and m.p for m in o.net.modules())
    o.factor=rd(root/'evidence/formal_lock.json')['factor']
    o.prev_rej=None
    o.b=ARM=='P25B'
    o.cb=0
def unflatten(o,theta):
    return [v.view(sh) for (n,sh,N),v in zip(o.param_info,theta.split([N for n,sh,N in o.param_info]))]
def raw(o,theta):
    d={n:t for (n,sh,N),t in zip(o.param_info,unflatten(o,theta))}
    return functional_call(o.net,d,(o.z,))
def view(o,theta):
    u=raw(o,theta)
    m=u[:,:2];a=m.tanh();sigma=sd(u,o.ag.model)
    z=sigma*o.noise
    return m,a,sigma,torch.stack(((m+z).tanh(),(m-z).tanh()),1),band_error(a[:160],o.y)
def protect(o,R,base):
    joins=[];passed=True
    for i,j in [(64,128),(128,160)]:
        # Match the reference implementation including both signs of the same Gaussian draw.
        a=R[1][i:j];b=base[1][i:j];y=o.y[i:j]
        rng=R[3][i:j];rb=base[3][i:j]
        ok,peak=limits(a[None],b,y,torch.arange(j-i,device=y.device)//4,rng[None],rb)
        noise=(rng-rb).abs()
        q=[float(d) for d in (peak.mean(),peak.max(),noise.mean(),noise.max())]
        f=all(u<=v*o.factor for u,v in zip(q,(.003,.02,.01,.15))) if o.factor!=1 else bool(ok[0])
        joins.append(q);passed=passed and f
    return passed,joins
def project(o,old,trial,B,V):
    alpha_log=[]
    for a in [1.,.5,.25,0.]:
        t=trial if a==1 else old if not a else old+a*(trial-old)
        u=V if a==1 else B if not a else view(o,t)
        ok,q=protect(o,u,B)
        alpha_log.append([a,ok,q])
        if ok:return t,u,a,alpha_log
    raise AssertionError('infeasible identity')
def ordinary(o,b):
    z=o.z[:64]
    u=o.net(z)[:,:2]
    losses=(F.binary_cross_entropy_with_logits(2*u[:,0],(o.y[:64,0]+1)/2,reduction='none'),F.smooth_l1_loss(u[:,1].tanh(),o.y[:64,1],beta=.05,reduction='none'))
    o.add=[];axis=[]
    for j,L in enumerate(losses):
        per=avg(L.reshape(8,8),o.mask[:64].reshape(8,8))
        loss=(per*o.weights[:8]).mean()
        h=maskrows(flat(torch.autograd.grad(loss,o.pi,retain_graph=j==0)))
        n=h.norm();cap=b*.1/math.sqrt(2);clip=(cap/n.clamp_min(1e-12)).clamp(max=1.)
        d=h*clip
        o.add.append(unflatten(o,d))
        axis.append(dict(loss=float(loss.detach()),g=float(n),cap=float(cap),post=float(d.norm()),factor=float(clip)))
        torch._foreach_add_([p.grad for p in o.pi],o.add[-1])
    o.row.update(axis=axis,aux_grad=sum(w['g'] for w in axis))
def terms(o,u,z,tail):
    mu=u[0][:128]
    per=pseudo_huber1(distance_to_band(mu,o.y[:128]))
    parts=torch.stack([grouped(per[:,i],o.mask) for i in [0,1]],1)*o.weights[:,None]
    N,K=z
    n=(parts*N[:,None]).sum(0)/N.sum().clamp_min(1)
    k=(parts.mean(1)*K).sum()/K.sum().clamp_min(1)
    edge,active=tail
    m=pseudo_huber1((mu[:64].abs()-edge).relu())
    t=(m*active).sum()/active.sum().clamp_min(1)
    return n,k,t
def fixed(o,P):
    mu=P[0][:64];a=P[1][:64];v=P[4]
    bad=grouped(v[:128].amax(1),o.mask)>0
    z=(o.roles,bad&~o.roles)
    mask=(a.abs()>=.999)&(a*o.y[:64]>0)&(v[:64]==0)&o.mask[:64,None]
    edge=(math.atanh(.98)+2*P[2][:64].detach()).clamp_min(math.atanh(.999))
    excess=(mu.abs()-edge).relu()*mask
    idx=excess.view(8,16).argmax(1)
    active=F.one_hot(idx,16).bool().reshape(64,2)&(excess>0)
    return z,(edge,active)
def labels(o,U):
    v=U[4][:64].view(8,8,2)
    return (v*o.mask[:64].view(8,8,1)).sum(1)/o.mask[:64].view(8,8,1).sum(1)
def correction(o,t,P,B,budget,drop=''):
    z,tail=fixed(o,P)
    if drop in ('N','K'):
        z=tuple(torch.zeros_like(p) if k==drop else p for k,p in zip('NK',z))
    if drop=='M':tail=(tail[0],torch.zeros_like(tail[1]))
    with torch.enable_grad():
        th=t.detach().clone().requires_grad_()
        n,k,m=terms(o,view(o,th),z,tail)
        grads=[-maskrows(torch.autograd.grad(val,th,retain_graph=j<3)[0]) for j,val in enumerate([n[0],n[1],k,m])]
    nx,ny,K,M=map(unit,grads);N=unit(nx+ny);J=unit(N+K)
    dirs=[('N',N),('K',K),('J',J),('JM',.9*J+.1*M),('M',.1*M)]
    best=None;tried=[];log=[]
    ref=labels(o,P)
    for tag,d in [('none',None)]+dirs:
        for factor in ([0.] if d is None else [1.,.25]):
            x=t if d is None else t+budget*factor*d
            if any(torch.equal(x,u) for u in tried):continue
            tried.append(x)
            U=P if not factor else view(o,x)
            ok,guard=protect(o,U,B)
            v=labels(o,U)
            teacher=float(((v-ref).mean(1)*o.weights[:8]).mean())
            dv=[float(U[4][i:j].mean()-P[4][i:j].mean()) for i,j in [(64,128),(128,160)]]
            nn,kk,mm=terms(o,U,z,tail)
            obj=float(nn.mean()+kk+.05*mm)
            move=float((x-t).norm())
            passed=(not factor and drop=='projection') or (ok and max(dv)<=.001 and teacher<=0)
            byrole=[]
            for a in [o.roles[:8],~o.roles[:8]]:
                byrole.append((v-ref)[a].amax(0).tolist() if a.any() else None)
            log.append(dict(name=tag,factor=factor,pass_guard=ok,checks=guard,teacher=teacher,old=dv,worst=byrole,valid=passed,obj=obj,move=move,parts=[float(nn.mean()),float(kk),float(mm)]))
            if passed and (best is None or (obj,move)<best[:2]):best=(obj,move,x,U,len(log)-1)
    assert best is not None and log[0]['valid'] and math.isfinite(best[0])
    meta=dict(choices=log,selected=best[-1],gradients=[float(h.norm()) for h in grads],direct=[float(u.norm()) for u in (N,K,M)],tail=tail[1].sum(0).tolist(),N=int(z[0].sum()),K=int(z[1].sum()),weak_only=bool(z[0].any() and not (z[0]&(o.weights==1)).any()),ndotk=float(N@K))
    return best[2],best[3],meta

def diag(o,base,Q):
    out=[]
    for i,j in [(0,64),(64,128),(128,160),(160,len(o.x))]:
        d=(Q[1][i:j]-base[1][i:j]).abs()
        out.append([float(d.max()),float(d.mean()),float((Q[3][i:j]-base[3][i:j]).abs().max()),float((Q[2][i:j]-base[2][i:j]).abs().max())])
    return out
def delta(o,b,t):
    return dict(dp=float((b-t).norm()),actions=diag(o,view(o,b),view(o,t)))
def local(o,old,R,Q,final,ablate):
    rows={}
    for key,p in ablate.items():
        w=view(o,p)
        rows[key]=dict(net=float((p-old).norm()),delta=float((final-p).norm()),compare=diag(o,Q,w),V=labels(o,w).mean(0).tolist(),protect=[float(w[4][i:j].mean()) for i,j in [(64,128),(128,160)]])
    return rows
def tick(o,optim):
    k=o.k;r=o.row;step=k+1;slot=k%16==0
    adam=torch.stack([optim.state[p]['step'] for p in o.pi])
    assert bool((adam==step).all())
    r.update(adam_step=int(adam[0]),guard=0,alpha=1.,guard_dp=0.,guard_da=0.,aux_dp=0.,aux_da=0.,slot=int(slot),lam=float(o.owner.pid.readings['lambda_eff']))
    old=o.old;R=flat(o.pi);budget=(R-old).norm()
    assert torch.isfinite(budget)
    r.update(proposal=float(budget),submit_dp=float(budget))
    if not slot and not o.b:return
    B=view(o,old);U=view(o,R)
    if slot:
        a,m,v=o.sh.calc(o.full25)
        calc=flat(a);error=float((calc-R).norm())
        assert error<=1e-6
        for i,p in enumerate(o.pi):
            state=optim.state[p]
            assert torch.equal(state['exp_avg'],m[i]) and torch.equal(state['exp_avg_sq'],v[i])
        err_a=float((view(o,calc)[1]-U[1]).abs().max())
        r.update(noise=error,action_noise=err_a)
    else:error=err_a=0.
    if o.b:
        t,P,alpha,checks=project(o,old,R,B,U)
        r.update(guard=1,alpha=alpha,alpha_checks=checks,guard_dp=float((t-R).norm()),guard_da=float((P[1]-U[1]).abs().max()))
        r['projection_move']=float((t-old).norm())
        r['repeat_cos']=float(F.cosine_similarity((R-old)[None],o.prev_rej[None])) if o.prev_rej is not None else None
        o.prev_rej=R-old if alpha<1 else None
        if slot:
            final,Q,meta=correction(o,t,P,B,budget)
            r.update(search=meta,aux_grad=sum(meta['gradients']))
        else:final= t;Q=P
        if final is not R:torch._foreach_copy_(o.pi,unflatten(o,final))
        assert torch.equal(flat(o.pi),final)
    else:
        t=flat(o.sh.calc(o.off25)[0]);P=view(o,t);Q=U;final=R
        for i,add in enumerate(o.add):
            ab=flat(o.sh.calc(torch._foreach_add(o.off25,o.add[1-i]))[0])
            r['axis'][i].update(**delta(o,ab,final))
    r['submit_dp']=float((final-old).norm())
    r['drift']=[diag(o,a,b) for a,b in [(o.pre,B),(B,U),(U,P),(P,Q),(o.pre,Q)]]
    r['debt']=[w[4][64:160].reshape(24,8).mean(1).tolist() for w in (o.pre,B,U,P,Q)]
    r['peaks']=[(b[4][64:]-a[4][64:]).relu().reshape(24,8).amax(1).tolist() for a,b in [(o.pre,B),(B,U),(B,P),(B,Q)]]
    if not slot:return
    r['raw_dp']=dp=float((final-t).norm())
    r['raw_da']=da=float((Q[1]-P[1]).abs().max())
    r['aux_dp']=dp if dp>max(1e-9,5*error) else 0.
    r['aux_da']=da if da>max(1e-6,5*err_a) else 0.
    r['effective']=r['aux_dp']>0 and r['aux_grad']>0
    r['act_effective']=bool(r['effective'] and r['aux_da']>0)
    r['sat']=(Q[1][:64].abs()>=.999).float().mean(0).tolist()
    diff=P[4][:64]-Q[4][:64];ref=P[1][:64]
    ok=o.mask[:64,None];bad=(ref.abs()>=.999)&(P[4][:64]>0)
    margin=(P[0][:64].abs()-Q[0][:64].abs())>1e-6
    dx=(P[1][:64]-Q[1][:64]).abs()
    def reduce(x):return (x & ok).view(8,8,2).sum(1).tolist()
    r['permap']=dict(improve=reduce(diff>1.e-6),worse=reduce(diff< -1.e-6),wrong=reduce(bad),fixed=reduce(bad&(diff>1.e-6)),only_mu=reduce((ref.abs()>=.999)&margin&(dx<=1e-6)),change=reduce(dx>1e-6),lowmargin=reduce((Q[0][:64].abs()<math.atanh(.999))))
    r['scale_max']=float((Q[2]-P[2]).abs().max())
    assert torch.equal(t[-2:],final[-2:]) and torch.equal(t[-1028:-4],final[-1028:-4])
    if o.kg is not None:
        ab=flat(o.sh.calc(torch._foreach_sub(o.full25,o.kg))[0])
        r.update(pi_effect=float((R-ab).norm()),pi_noise=error)
        if r['pi_effect']<=max(1e-9,5*error):r.update(pi_zero='fp32_no_displacement',pi_effect=0.)
    o.count.update(seq_slots=1,seq_effect=int(r['effective']),seq_action=int(r['act_effective']))
    if r['effective']:o.last25=step
    r['gap']=step-o.last25
    if k%1000<16:
        ablate=dict(no_added=t,proposal=R)
        if o.b:
            for label in ['N','K','M']:
                ablate['no_'+label]=correction(o,t,P,B,budget,label)[0]
            ablate['no_projection']=correction(o,R,U,B,budget,'projection')[0]
            ablate['matched_norm']=old+(R-old)*((final-old).norm()/budget.clamp_min(1.e-12))
        else:ablate['no_added']=t
        r['local']=local(o,old,R,Q,final,ablate)
        if k==100000:
            r['policy_hash']=digest(policy_state(o.ag.model.state_dict()))
            save(root/'fast/first_witness.pt',dict(theta0=old.cpu(),R=R.cpu(),P=t.cpu(),final=final.cpu(),grad=flat(o.full25).cpu(),common=flat(o.off25).cpu(),state=o.sh.state,z=o.z.cpu(),x=o.x.cpu(),labels=o.y.cpu(),noise=o.noise.cpu(),watch=o.guardmaps))
    o.sh=None
