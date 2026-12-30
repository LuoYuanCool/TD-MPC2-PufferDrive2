from train import create_agent,base,restore_agent,route_spec,policy_actions
from plan24 import *
from control24 import lock,freeze,write,get,rd
from train_optim import check_equal
import C_v11.imagination as im
def run():
 os.chdir(ROOT)
 l=lock('gpuwire')
 if Path('evidence/gpu.json').exists():return
 freeze('gpuwire',['wire_gpu.py','plan24.py','pilot24_readout.py','P24C/pilot_01/pilot_model.py','fast/wire.pt'])
 base.enforce_strict_fp32(1,label='wire')
 d=get('bulk/parent/resume-00100000.pt');assert d['replay']['total_rows']==499540 and d['extra20']['last']==99961 and d['extra20']['count']['ranking']==1600
 ag,*_=create_agent(d['native_layout'],'D',seed=1,compile_flag=False)
 m=ag.model;old=m.pi;orig=im.sampled_action
 ln=restore(ag,route_spec('D'),d,restore_agent)
 w=get('fast/wire.pt');m.eval()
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
 assert digest(policy_state(m.state_dict(),True))==rd('evidence/probe_data.json')['init']
 with torch.no_grad():
    m._plan.read[0].weight.fill_(.04);m._plan.read[1].weight.fill_(-.08)
 n=testcpu('new')
 torch.cuda.set_rng_state(rng);a,i=m.pi(z,None);shift=m._plan(z)[0]
 assert torch.equal(a,transport(a0,shift)) and torch.equal(i['mean'],transport(r['mean'],shift))
 assert torch.equal(i['entropy'],-log_density(-r['entropy'],shift))
 torch.cuda.set_rng_state(rng);assert np.array_equal(policy_actions(ag,w['x'],False),a.detach().cpu().numpy())
 assert a.abs().max()<=1 and not torch.equal(a,a0)
 seen=[]
 def count(m,z,eps):
    v=orig(m,z,eps);y=suffix(m,z,eps)
    torch.testing.assert_close(y,transport(v,m._plan(z)[0]),rtol=0,atol=1.e-6)
    seen.append(float((v-y).detach().abs().max()));return y
 im.sampled_action=count
 b=torch.ones_like(a[:,:1]).bool()
 vals=im.rollout(ag,ln.online.read,z,a,[torch.randn_like(a) for _ in range(3)],b.float(),b,True)
 gs=torch.autograd.grad(sum(v.sum() for v in vals),ln.pi_params)
 assert len(seen)==3 and min(seen)>0 and all(g.norm()>0 for g in gs[-18:])
 st=policy_state(m.state_dict(),True)
 net=newplan(ag.device);net.load_state_dict({k[6:]:v for k,v in st.items() if k.startswith('_plan.')})
 assert torch.equal(shift,net(z)[0])
 x,y,_=net.supervised(z,m._pi(z),torch.zeros_like(a),torch.zeros(len(a),12,2,device=z.device),torch.ones(len(a),12,device=z.device))
 for j in [0,1]:
    v=torch.autograd.grad((x+.25*y)[:,j].mean(),axis_params(net,1-j),allow_unused=True,retain_graph=True)
    assert all(g is None or not g.count_nonzero() for g in v)
 try:policy_state(get('fast/parent.pt'),True)
 except AssertionError:pass
 else:raise RuntimeError('corrupt policy accepted')
 write('evidence/gpu.json',dict(old_cpu_max=o,new_cpu_max=n,zero_match=True,h3=seen,grads=[float(g.norm()) for g in gs[-18:]],names=names(ag),rows=d['replay']['total_rows'],old_ranking=1600,last=99961,seed=1))
 print('GPU_WIRE_OK')
if __name__=='__main__':run()
