"""Disposable interface and graph tests. Never loads optimizer state or takes an Adam step."""
from loss32 import *
from bank32 import Packet,empty
from types import SimpleNamespace
def test():
    mem=empty()
    bank=Packet(0,mem)
    dp=load(J/'packet/0.pt');mem.update(anchors=dict(enumerate(dp['anchors'])),search=dp['hist'])
    bank=Packet(0,mem)
    env,ag,rep,pi,spec=setup()
    try:
        st=load(J/'ck/zero.pt')
        assert digest(pi)==st['actor']
        read=OnlineReadout(st['readout'],ag.device)
        lr=makelearner(ag,spec,read)
        step=Step(lr,pi,bank,0)
        br,g,h,info=bank.sample(1,ag.device)
        print('DATA',info,[list(z.shape) for z in br+g+h])
        step.trace=True
        w,e,d=step.world_aux(*br,*g)
        s,u,a=step.actor_aux(br[0][:,0,0],*g)
        print('GRAD',dict((k,float(v)) for k,v in (d|a).items()),float(norm(e)),float(norm(s)),float(norm(u)))
        assert torch.allclose(roles32.group_loss(g[1],g[1],g[2]),group_terms(g[1],g[1],g[2]).sum()/info['groups'])
        old,r0,act=step.before(*h)
        out=step.correct(*old[0],*old[1],r0,*g,*h)
        assert out['enc_pull']==out['head_pull']==0
        assert digest(pi)==st['actor'] and not ag.optim.state and not ag.pi_optim.state
        z=ag.model.encode(br[0][:,0].transpose(0,1).repeat(1,16,1),None)
        pk=torch.zeros((3,256,9),device=ag.device);pk[...,5:7]=1;pk[...,8]=1
        ag.model.train();ag.trace32=True
        step.actor_grad(z.detach(),pk,lr._lam_buf.fill_(0),lr._d_buf.fill_(0))
        print('H3',step.main_temporal,'frozen',all(p.grad is None for p in step.wm))
        assert step.main_temporal[0]>0 and torch.isfinite(step.main_temporal).all() and all(p.grad is None for p in step.wm)
        print('PASS',digest(pi),out['anchor_states'])
    finally:env.close()
if __name__=='__main__':test()
