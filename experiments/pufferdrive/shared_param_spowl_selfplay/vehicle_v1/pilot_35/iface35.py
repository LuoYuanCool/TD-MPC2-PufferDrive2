"""In-memory tensor and inference checks. No real learner update or rollout."""
from loss35 import *
from bank35 import ref
def test():
    assert not (J/'ck/latest.json').exists() and not (J/'STOP').exists()
    meta=json.loads((J/'proof/zero.json').read_text())
    pi,h=get_actor(0);dyn=load(J/'snap/f0.pt')['model']
    d=load(J/'packet/0.pt')
    assert d['actor']==meta['actor']==h and meta['optimizer_states']==[0,0]
    assert pi.head[0].B.size(-1)==5
    device='cuda'
    pi=pi.to(device);dyn=dyn.to(device)
    obs=torch.tensor(np.stack([p['real'][:,0] for p in d['fm'][:16]]),device=device)
    z=torch.cat((state_from_obs(obs),pi.e(obs)),-1).detach()
    assert z.shape==(16,2,548)
    teacher=pi(obs).detach().tanh()
    ex=ops35.descriptor(pi(obs).detach())
    fixture=(obs,ex,torch.ones(16,6,device=device,dtype=torch.bool),torch.ones(16,device=device,dtype=torch.bool))
    e=list(pi.e.parameters());a=list(pi.head.parameters());ps=e+a
    assert len(set(ps))==len(ps) and not any('outcome' in n or n.endswith('.K') for n,p in pi.named_buffers())
    opt=torch.optim.Adam([dict(params=e,lr=9.e-5),dict(params=a,lr=3.e-4)],capturable=True,eps=1.e-5)
    w=torch.ones(16,2,device=device);mu0=pi(obs)
    # Synthetic old-label check uses only this run's observations and no outside weights.
    gs=grads(ops35.point(mu0,teacher.roll(1,0),w[:,None,:]),ps)
    for p,g in zip(ps,gs):p.grad=g
    p1,state=propose(opt,ps,gs);eq=native_check(opt,p1,state)
    before=digest(pi)
    factors,_,selected,_,_=limit(pi,p1,fixture)
    assert not opt.state and before==digest(pi)
    with torch.no_grad():
        cloned=copy.deepcopy(pi)
        for new,old in zip(cloned.parameters(),ps):
            alpha=factors[0] if any(old is p for p in e) else factors[1]
            new.copy_(p1[old] if alpha==1 else old+alpha*(p1[old]-old))
        error=float((selected-cloned(obs)).abs().max());assert error<2.e-6
    with freeze(a):
        zz=z;act=teacher
        for t in range(3):zz=dyn(torch.cat([zz,act],-1))
        g=grads(ops35.wm_response(pi.head(zz)[...,:2],mu0.detach(),w),list(dyn.parameters()))
        ng=float(norm(g));assert ng>0
    assert h==digest(pi)
    out=dict(run=RUN,actor=h,dim=list(z.shape),F_grad=ng,E_grad=float(norm(gs[:len(e)])),H_grad=float(norm(gs[len(e):])),
          fixture_selection=factors,adam_error=eq,check_error=error,official_commits=0)
    atom(J/'proof/iface.json',out,True);print(out)
if __name__=='__main__':test()
