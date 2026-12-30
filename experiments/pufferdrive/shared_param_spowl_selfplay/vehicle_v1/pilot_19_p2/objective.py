import torch,sys
from train import create_agent,base,Learner,OnlineReadout
from locate import root,find
from cohorts17 import write
base.enforce_strict_fp32(1,label='objective19')
a=sys.argv[1];k=int(sys.argv[2])
ck=torch.load(find(a,k),map_location='cpu',weights_only=True,mmap=True)
ag,_,_=create_agent(ck['native_layout'],ck['spec']['method'],seed=1,compile_flag=False)
rd=OnlineReadout(ck['readout'],ag.device)
lr=Learner(ag,ck['calibration'],ck['spec'],rd)
ag.load(ck)
ag.scale.load_state_dict(ck['scale'])
lr.load_state_dict(ck['learner'])
lam=ck['pid_readings']['lambda_eff'];d=ck['pid_readings']['d_k']
assert abs(float(ag.model.lagrange_multiplier)-lam)<1.e-4
samples=torch.load(root/'heldout/states.pt',map_location='cpu',weights_only=True)
out=[]
for name,obs,packed in [('fixed',samples['obs'],samples['packed'])]:
    ag.model.eval()
    with torch.no_grad():z=ag.model.encode(obs.to(ag.device),None)
    packed=packed.to(ag.device)
    ag.model.train()
    ag.model.target_task_values.eval()
    ag.model.target_cost_values.eval()
    for draw in range(17):
        torch.manual_seed(191999+draw)
        if draw==0:torch.cuda.set_rng_state(lr.imagination_rng,ag.device)
        (reward,cost),_,vals,local,_=lr.objectives(z,packed,update_scale=False)
        value=-(reward+lam*(cost-d))/(1+lam)
        grad=torch.autograd.grad(value,lr.pi_params)
        valid,act,info,_,_,ps=local
        assert valid.all()
        dr,sg,p=[float(v.detach().mean()) for v in vals]
        out.append(dict(arm=a,k=k,data=name,draw=draw,scale=float(ag.scale.value),lam=lam,d=d,
            drive=dr,goal=sg,risk=p,pred_safe=float(ps.detach().mean()),entropy=float(info['scaled_entropy'].detach().mean()),
            reward=float(-reward.detach()),cost=float(cost.detach()),objective=float(value.detach()),grad=float(torch.stack([g.norm() for g in grad]).norm())))
dir=root/'diag'/a
dir.mkdir(parents=True,exist_ok=True)
write(dir/f'{k}_objective.csv',out)
print('OBJECTIVE',out[0])
