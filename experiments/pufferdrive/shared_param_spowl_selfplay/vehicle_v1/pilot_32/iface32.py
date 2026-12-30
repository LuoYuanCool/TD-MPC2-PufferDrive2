from setup32 import *
import ops32,roles32
def test():
 roles32.selftest()
 env,ag,rep,pi,spec=setup()
 try:
    dev=ag.device;m=ag.model
    x=torch.tensor(env.actor_observations()[env.active_mask.astype(bool)][:16],device=dev)
    z=m.encode(x,None);cpu=copy.deepcopy(pi).cpu().eval()
    d=(cpu(x.cpu()).to(x)-pi(x)).abs().max()
    assert d<1e-4 and z.shape==(16,548)
    assert torch.equal(z[:,-1],x[:,-2])
    assert m.encode(x.reshape(2,8,-1),None).shape==(2,8,548)
    a=pi(x).tanh()
    t=m.next(z,a,None);assert torch.allclose(t[:,-1],z[:,-1]-1/90)
    (m.tail32(t).mean()+pi(x).mean()).backward()
    q=[float(p.grad.norm()) for p in (pi.e.partner.q.weight,pi.e.road.q.weight,m._dynamics.net[0].B,pi.head[0].B)]
    assert all(v>0 for v in q),q
    tok=torch.randn(5,31,64,device=dev)
    assert torch.equal(pi.e.partner(tok,torch.zeros(5,31,7,device=dev),torch.randn(5,8,device=dev)),tok.max(1).values)
    st=torch.zeros(1,3)
    assert ops32.score3(st,st+1,st,st[:,0])==0.
    b=tuple((torch.nn.Parameter(torch.ones(2)),) for i in range(2))
    v=tuple((torch.zeros(2),) for i in range(2))
    u=sum(a[0].square().sum() for a in b)
    out=ops32.correct(b,v,u.detach()*0,u,-u)
    assert out['relative_bound']<=.50001
    assert not ag.optim.state and not ag.pi_optim.state
    print('PASS',float(d.detach()),q,z.shape,spec['imagine_h'],len(ag.optim.param_groups))
 finally:env.close()
test()
