import torch,sys
from train import create_agent,base,Learner,OnlineReadout
from locate import root,find
from cohorts17 import write
base.enforce_strict_fp32(1,label='objective21')
a=sys.argv[1];k=int(sys.argv[2])
import numpy as np
from C_v11.imagination import rollout
from all_agents_env import DDR_PARAMS_PATH
from common import math as tdmath
import json,csv
ck=torch.load(find(a,k),map_location='cpu',weights_only=True,mmap=True)
ag,_,_=create_agent(ck['native_layout'],ck['spec'].get('method','D'),seed=1,compile_flag=False)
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
# Conditional rank on one valid decision with the native randomized suffix and native Q pair.
# Entropy is a state regularizer. Use common actor draw for the two forced initial actions.
@torch.no_grad()
def paired(cohort,source):
    bank=torch.load(root/'heldout'/cohort/f'{source}.pt',map_location='cpu',weights_only=False)
    pairs=bank['pairs']
    rows={int(r['map_id']):r for r in csv.DictReader((root.parent/'manifests/train.csv').open()) if r['is_sdc']=='True'}
    ddr=json.loads(DDR_PARAMS_PATH.read_text())
    amp=torch.tensor([[ddr['goal_weight']*np.clip((float(rows[p['m']]['initial_distance'])-2)/ddr['goal_ramp_m'],0,1)] for p in pairs],dtype=torch.float32,device=ag.device)
    x=torch.tensor(np.stack([p['x'][-1] for p in pairs]),device=ag.device)
    ag.model.eval()
    z=ag.model.encode(x,None)
    ag.model.train();ag.model.target_task_values.eval();ag.model.target_cost_values.eval()
    actions=[torch.tensor(np.stack([p[side] for p in pairs]),device=ag.device) for side in ('good','bad')]
    totals=[]
    for draw in range(17):
        torch.manual_seed(202612230+draw)
        if not draw:torch.cuda.set_rng_state(lr.imagination_rng,ag.device)
        _,info=ag.model.pi(z,None)
        entropy=info['scaled_entropy']
        noises=[torch.randn_like(actions[0]) for _ in range(3)]
        state=torch.cuda.get_rng_state(ag.device)
        ys=[]
        for v in actions:
            torch.cuda.set_rng_state(state,ag.device)
            dr,go,ri=rollout(ag,lr.online.read,z,v,noises,torch.ones_like(amp),torch.ones_like(amp,dtype=torch.bool),True)
            js=(ag.cfg.entropy_coef*entropy+ag.scale(dr+amp*go)-lam*(ri/lr.pid.scale-d))/(1+lam)
            ys.append(torch.cat((js,dr,go,ri,entropy),1))
        totals.append(torch.stack(ys))
    t=torch.stack(totals);avg=t.mean(0).cpu().numpy()
    vals=[]
    for i,p in enumerate(pairs):
        row=dict(sid=p['id'],mid=p['m'],side=p['side'],draws=len(totals),correct=int((t[:,0,i,0]>t[:,1,i,0]).sum()),
                 scale=float(ag.scale.value),lambda_eff=lam,budget=d)
        for j,tag in enumerate(('J','drive','goal','risk','entropy')):
            row.update({tag+'_good':avg[0,i,j],tag+'_bad':avg[1,i,j]})
        vals.append(row)
    write(dir/f'{k}_{cohort}_{source}_conditional.csv',vals)
    torch.save(t.cpu(),dir/f'{k}_{cohort}_{source}_conditional.pt')

for bank in sys.argv[3:]:
    fn=dir/f'{k}_diagnostic_{bank}_conditional.csv'
    if not fn.exists():
        paired('diagnostic',bank)
        print('CONDITIONAL',fn)
