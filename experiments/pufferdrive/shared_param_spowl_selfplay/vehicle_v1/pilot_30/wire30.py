"""Read-only isolated preflight. Cloned Adam math on process-local weights, no trainer commit."""
import train30 as tr,loss30 as ls,bank30 as bk,net30 as nt
from train30 import *
from segment30 import *
def preflight():
    ticket=lock('train')
    mode=sys.argv[1];assert mode in ('scratch','resume')
    sandbox=J/'proof'/('sandbox_'+str(time.time_ns()))
    sandbox.mkdir()
    def isolated(name,v):
        with (sandbox/name).open('a') as f:f.write(json.dumps(v,allow_nan=False)+'\n')
    for mod in (tr,ls,bk):mod.log=isolated
    tr.status=lambda *a,**kw:None
    bk.packet_csv=lambda meta:None
    ls.atom=lambda p,v,js=False:nt.atom(sandbox/p.name,v,js)
    t=Train(mode,RUN,sandbox)
    try:
        ag=t.ag;pi=t.pi;k=t.k;s=k+1
        assert k%1000 or not k
        if not k:t.bank=Packet(0,t.mem,t.pi,ag.model._dynamics)
        if not k%16:t.collect()
        outcome=t.rep.pop_outcome(t.world,16-k%16)
        batch=t.rep._prepare_batch(t.data[k%16])
        sig=signature(t,batch)
        print("INPUT",sig)
        original=[len(ag.optim.state),len(ag.pi_optim.state)]
        def instead(opt,ps):
            @torch.no_grad()
            def functional():
                actual=shadow(opt,ps,[p.grad for p in ps])
                torch._foreach_copy_(ps,actual)
            return functional
        t.step.dry=True
        with patch.object(ag.optim,'step',instead(ag.optim,t.step.wm)),patch.object(ag.pi_optim,'step',instead(ag.pi_optim,t.step.actor)):
            row=t.step.call(s,batch,outcome,t.bank)
        assert original==[len(ag.optim.state),len(ag.pi_optim.state)]
        if not k:
            assert original==[0,0]
            assert row['segment_delta']>row['null_delta'] and row['segment_action']>row['null_action']
        else:assert sig==json.loads((J/f'proof/input_{s}.json').read_text())
        evidence=dict(batch=sig,actor=digest(pi),model=digest(ag.model),row=row,states=original,sandbox=str(sandbox))
        print('LOCAL FUNCTIONAL ONLY',evidence)
        with torch.no_grad():
            x=batch[0][0,:32]
            planner=Planner(ag,t.lr.online.read)
            plan=planner.evaluate(x.cpu().numpy(),np.zeros((len(x),3,2),'f'),np.ones(len(x),'f'))
            print('planner evaluated',type(plan))
        if not k:assert not (J/'ck/latest.json').exists()
        atom(J/'proof'/('preflight.json' if not k else f'reload_next_{s}.json'),evidence,True)
        print('PASS ZERO NO COMMIT' if not k else 'PASS NEXT NO COMMIT')
    finally:t.ep.close();t.cfile.close();t.env.close();t.io.shutdown()
if __name__=='__main__':preflight()
