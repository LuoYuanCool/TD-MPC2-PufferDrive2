from train import create_agent,base,restore_agent,route_spec,policy_actions
from base25 import *
from train_optim import check_equal
import C_v11.imagination as im
def run():
 os.chdir(root)
 l=lock('gpuwire')
 if Path('evidence/gpu.json').exists():return

 base.enforce_strict_fp32(1,label='wire')
 d=get(PARENT);assert d['replay']['total_rows']==499540 and d['extra20']['last']==99961 and d['extra20']['count']['ranking']==1600
 ag,*_=create_agent(d['native_layout'],'D',seed=1,compile_flag=False)
 m=ag.model;old=m.pi;orig=im.sampled_action
 ln=restore(ag,route_spec('D'),d,restore_agent)
 w=get(HOME/'P25A/fast/wire.pt');m.eval()
 z=m.encode(torch.tensor(w['x'],device=ag.device),None).detach()
 rng=torch.cuda.get_rng_state();a0,r=old(z,None);torch.cuda.set_rng_state(rng)
 a,i=m.pi(z,None)
 assert torch.equal(a,a0) and all(torch.equal(i[k],r[k]) for k in ('mean','log_std','entropy','scaled_entropy'))
 eps=torch.randn_like(a)
 assert torch.equal(orig(m,z,eps),im.sampled_action(m,z,eps))
 def testcpu(key):
    x=policy_actions(ag,w['x'],True)
    e=float(np.abs(w[key]-x).max());print('CPU/GPU',key,e)
    assert np.allclose(w[key],x,rtol=0,atol=2.e-4)
    return e
 o=testcpu('old')
 assert digest(policy_state(m.state_dict()))==rd('evidence/point.json')['sha']

 assert not hasattr(m,'_plan') and list(m._pi.parameters())==list(ln.pi_params)
 torch.cuda.set_rng_state(rng);assert np.array_equal(policy_actions(ag,w['x'],False),a.detach().cpu().numpy())
 seen=[]
 def check(model,z,noise):
    u,v=model._pi(z).chunk(2,-1)
    expected=(u+noise*(model.log_std_min+.5*model.log_std_dif*(v.tanh()+1)).exp()).tanh()
    r=orig(model,z,noise)
    torch.testing.assert_close(r,expected,rtol=0,atol=1e-6)
    seen.append(float((r-expected).abs().max().detach()))
    return r
 im.sampled_action=check
 b=torch.ones_like(a[:,:1]).bool()
 vals=im.rollout(ag,ln.online.read,z,a,[torch.randn_like(a) for _ in range(3)],b.float(),b,True)
 gs=torch.autograd.grad(sum(v.sum() for v in vals),ln.pi_params)
 assert len(seen)==3 and len(gs)==10
 write('evidence/gpu.json',dict(arm=ARM,old_cpu_max=o,H3=seen,grad=[float(g.norm()) for g in gs],names=names(ag),actor=True,logprob=True,base=True))
 print('GPU_WIRE_OK')
if __name__=='__main__':run()
