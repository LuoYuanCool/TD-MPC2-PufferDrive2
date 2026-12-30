"""Read-only wiring checks. Never pop or advance a replay, PID, scale, optimizer, environment or sampler."""
from loss29 import *
from bank29 import *
from train_optim import check_equal
def test():
    lockfile=lock('train');assert not (J/'ck/latest.json').exists()
    env,ag,rep,pi,spec=setup();m=ag.model
    try:
        st=load(J/'ck/zero.pt')
        assert st['run']==RUN and st['k']==0 and digest(pi)==st['actor']
        m.load_state_dict(st['model'])
        check_equal(m.state_dict(),st['model'])
        rd=OnlineReadout(st['readout'],ag.device)
        lr=makelearner(ag,spec,rd);lr.load_state_dict(st['learner'])
        v=Step(lr,pi,Ordinary(),torch.zeros((),device=ag.device))
        bank=Packet(0,empty())
        roots,lab,_=bank.sample(1)
        assert len(lab)>0 and len(roots)==2 and all(r['ok'][1] and abs(r['speed'])>2 for r in roots)
        print('real roots',[(r['m'],r['speed'],r['error']) for r in roots])
        data=response_input(roots,ag.device)
        with freeze(v.actor):
            h,y,t=respond(m,data);hg=grads(h,v.dyn)
            print('response',h.item(),norm(hg).item(),hg[0].norm().item())
            x,a,mask,p,g=targets29(lab,ag.device)
            u=pi(x);P,H=paired_behavior(u,a,mask,p);e=grads(P+.5*H,v.enc)
            print('teach',P.item(),H.item(),norm(e).item())
        with torch.no_grad():
            x=torch.tensor(np.stack([r['root'] for r in bank.pairs[:32]]),device=ag.device)
            raw=pi(x).tanh()
            exported=get_actor(0)[0](x.cpu()).tanh()
            err=(raw.cpu()-exported).abs().max().item();assert err<1e-4
            planner=Planner(ag,rd.read)
            plan=planner.evaluate(x.cpu().numpy(),np.zeros((len(x),3,2),'f'),np.ones(len(x),'f'))
            print('export',err,'planning',type(plan))
        # Repeat a nonterminal input in an isolated shape test. No losses enter an optimizer.
        x=x.repeat(8,1)
        ob=x[None].repeat(4,1,1)
        act=raw.repeat(8,1)[None].repeat(3,1,1)
        rew=torch.zeros((3,256,1),device=ag.device)
        pk=torch.zeros((3,256,9),device=ag.device);pk[...,5:7]=1;pk[...,8]=1
        w=v.world(ob,act,rew,pk)
        print('ordinary world',w,norm([p.grad for p in v.wm]))
        assert all(p.grad is None for p in v.actor)
        cf=shadow(ag.optim,v.dyn,[p.grad for p in v.dyn])
        ag.optim.zero_grad(set_to_none=True)
        with torch.no_grad():z=m.encode(ob,None)
        (r,c),*_=lr.objectives(z,pk,update_scale=False)
        r.backward()
        assert not any(p.grad is not None for p in v.wm)
        print('H3',r,c,norm([p.grad for p in v.actor]),'BF shadow',(v.dyn[0]-cf[0]).norm())
        assert not ag.optim.state and not ag.pi_optim.state and not rep.total_rows and not int(m.actor_update_count)
        assert digest(m)==json.loads((J/'proof/zero.json').read_text())['model']
        print('PASS ZERO NO COMMIT')
    finally:env.close()
if __name__=='__main__':test()
