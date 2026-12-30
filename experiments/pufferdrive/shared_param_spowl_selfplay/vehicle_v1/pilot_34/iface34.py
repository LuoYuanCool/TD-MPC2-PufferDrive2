from loss34 import *
from calibrate34 import choose34,offset
from bank34 import empty,Packet
from p31_fast import root31
from C_v11.imagination import sampled_action
from common import math as tdmath
import io
env,ag,rep,pi,spec=setup()
try:
 st=load(J/'ck/zero.pt')
 m=ag.model;m.load_state_dict(st['model']);m.eval()
 assert digest(pi)==st['actor'] and not pi.head.K.any() and not st['optim']['state'] and not st['pi_optim']['state']
 mem=empty();bank=Packet(0,mem,pi,True)
 rd=OnlineReadout(st['readout'],ag.device);lr=makelearner(ag,spec,rd)
 x=bank.dx;z=m.encode(x,None)
 # Signed shifts on disposable siblings of C0.
 record=dict(run=RUN,version=digest(pi),K_shape=list(pi.head.K.shape),test='memory only, zero Adam submissions',cases=[])
 with torch.no_grad():
    X,u=pi.parts(x)
    for c in [-.21,.21]:
        t=copy.deepcopy(pi);o=t(x);offset(t,1,c)
        a=t(x)-o
        assert (a[:,0]-c).abs().max()<2.e-6 and not a[:,1].any()
        t=copy.deepcopy(pi);offset(t,2,c);diff=t(x)-o
        assert (diff[:,0]-2*c*X[:,512]).abs().max()<2.e-6 and not diff[:,1].any()
        record['cases'].append([c,float(a[:,0].abs().max()),float(diff[:,0].abs().max())])
    assert choose34([dict(deltaS=0,deltaI=0,cost=0),dict(deltaS=1,deltaI=0,cost=.04),dict(deltaS=1,deltaI=0,cost=.02)])==2
    pi.head.K[516]=torch.tensor([.2,-.1],device=ag.device)
    mu0=pi(x)
    assert torch.allclose(mu0,m._pi(z)[:,:2])
    assert torch.allclose(mu0.tanh(),m.pi(z,None)[1]['mean'])
    assert torch.allclose(mu0.tanh(),root31(m,z,tdmath)[1]['mean'])
    assert torch.allclose(mu0.tanh(),sampled_action(m,z,torch.zeros_like(mu0)))
    from pilot_model import policy_actions
    assert np.allclose(mu0.tanh().cpu().numpy(),policy_actions(ag,x.cpu().numpy(),deterministic=True),atol=1e-5)
    tmp=io.BytesIO();torch.save(pi.state_dict(),tmp);tmp.seek(0)
    b=copy.deepcopy(pi);b.head.K.zero_();b.load_state_dict(torch.load(tmp,weights_only=False))
    assert digest(b)==digest(pi) and torch.equal(b(x),mu0)
    pi.head.K.zero_()
    assert digest(pi)==st['actor']
    raw=torch.zeros(4,31,7,device=x.device)
    assert not pi.e.residual(raw,pi.e.physical.partner_encoder(raw),torch.ones(4,11,device=x.device)).any()
 # In-memory real three-step graph (no replay consumption, no optimization).
 ls=bank.pairs[0][:8]
 data={v:tensor(np.stack([r[v] for r in ls]),ag.device) for v in ('root','delta','mask','Y','real','seq','ok')}
 root=m.encode(data['root'],None)
 y,a=episode(m,rd.read,root.detach(),m._pi,torch.zeros_like(data['delta'][:,0]),data['mask'])
 value=y[:,0]+y[:,1]-y[:,2]
 g=grads(value.sum(),[a,*pi.head.parameters()],True)
 dp=grads(historical(m,rd.read,data,bank.sources).sum(),list(m.outcome34.parameters())+list(pi.e.parameters())+list(m._dynamics.parameters()))
 record.update(first=float(g[0].norm()),actor=float(norm(g[1:])),pair=float(norm(dp)))
 assert min(record[t] for t in ('first','actor','pair'))>0
 assert not ag.optim.state and not ag.pi_optim.state
 atom(J/'proof/iface.json',record,True)
 print('INTERFACE PASS',record)
finally:env.close()
