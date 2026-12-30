"""Zero-step interface proof on the run's own packet. No optimizer commits or replay writes."""
from loss33 import *
from bank33 import Packet,empty
from p31_fast import response_d
from pilot33_core import cap
def test():
    env,ag,rep,pi,spec=setup()
    try:
        dev=ag.device;m=ag.model;init=load(J/'ck/zero.pt')
        assert digest(pi)==init['actor'] and init['run']==RUN
        lr=makelearner(ag,spec,OnlineReadout(init['readout'],dev))
        step=Step(lr,pi,None,None);mem=empty()
        bank=Packet(0,mem,pi,dry=True)
        snap,h=get_actor(0);assert h==digest(pi)
        rows=bank.sample(1)
        x=tensor(env.actor_observations()[env.active_mask.astype(bool)][:16],dev)
        z=m.encode(x,None)
        assert z.shape==(16,548) and torch.equal(z[:,-1],x[:,-2])
        assert m._pi[0].B.shape[1]==m._dynamics.net[0].B.shape[1]==5
        assert torch.equal(z[:,:4],torch.stack([x[:,0]*200,x[:,1]*200,x[:,2]*100,x[:,4]*30],-1))
        diff=(snap(x.cpu()).to(dev)-pi(x)).abs().max()
        assert diff<1e-4
        stats={};lengths={};data=pairdata(rows['pairs'],dev)
        with freeze(step.actor):
            eg=blocks(forms(ag,pi,rows,True,stats),step.enc,stats)
            fg=blocks(f_terms(m,data),step.dyn,stats) if data else {}
            assert all(p.grad is None for p in step.actor)
        with freeze(step.dyn):
            pg=blocks(forms(ag,pi,rows,False,stats),step.actor,stats)
        lengths={k:float(norm(g)) for k,g in (eg|fg|pg).items()}
        assert all(maths.isfinite(g) for g in lengths.values())
        if rows['new']:assert lengths['A_new']>0 and lengths['E_new']>0
        if rows['seg']:assert 'A_seg' in lengths
        if bank.meta['winners']:assert rows['new']
        if bank.meta['anchors']:assert rows['old']
        if bank.meta['eligible']:assert rows['pairs']
        if bank.meta['critical']:assert rows['resp']
        # Counterfactual errors live only in local logits, never alter any label in the packet.
        checks={}
        if rows['old']:
            g=rows['old'][0];ref=tensor(g['y'],dev)
            inside=torch.atanh(ref.clamp(-.999999,.999999)).requires_grad_()
            band=ref.new_tensor([.15,.06])
            assert point_band(inside,ref,band).sum()==0
            other=inside.detach().clone();other[...,0]=torch.where(ref[...,0]>0,-5.,5.);other.requires_grad_()
            dg=grads(point_band(other,ref,band).sum(),[other])[0]
            assert (dg[...,0]*(other.tanh()-ref)[...,0]>0).all()
            checks['outside_point']=float(dg.norm())
        if rows['resp']:
            r=tensor(rows['resp'][0]['a'],dev);v=torch.ones_like(r[:1],dtype=torch.bool)
            a=torch.atanh(r.clamp(-.999999,.999999))
            assert response_band(a[:1],a[1:],r[:1],r[1:],v)[0].sum()==0
            y=a.flip(0).requires_grad_()
            L,info=response_band(y[:1],y[1:],r[:1],r[1:],v)
            g=grads(L.sum(),[y])[0]
            assert info['error'].max()<2e-5 and (g[1]*(r[1]-r[0])).sum()<0
            checks['outside_resp']=float(g.norm())
        # Test only connectivity of zero-initialized tails. The real update records live masks and PID.
        sample=z.detach()[None].repeat(4,16,1)
        pk=torch.zeros((3,256,9),device=dev);pk[...,5:7]=1;pk[...,8]=1
        m.train();ag.trace33=True
        step.actor_grad(sample,pk,lr._lam_buf.fill_(0),lr._d_buf.fill_(0))
        vals=torch.stack(step.main_temporal)
        assert torch.isfinite(vals).all() and vals[0]>0 and all(p.grad is None for p in step.wm)
        assert digest(pi)==h and not ag.optim.state and not ag.pi_optim.state
        out=dict(run=RUN,actor=h,packet=bank.sha,initial_H3=vals.tolist(),cpu_max=float(diff.detach()),counts={k:len(v) for k,v in rows.items()},lengths=lengths,checks=checks)
        atom(J/'proof/iface.json',out,True);print('PASS',out)
    finally:env.close()
if __name__=='__main__':test()
