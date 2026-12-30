"""Reuse frozen wm.Scorer with Pilot19 checkpoints."""
import csv,sys,json,multiprocessing as mp
import numpy as np,torch
from types import SimpleNamespace
from sim18 import ROOT,C,sim,get
from all_agents_env import DDR_PARAMS_PATH
from common import math as tdmath
from C_v11.readout import load_for_eval
from C_v11.imagination import integrate,task_scores
from C_v6.cv6_model import ClockDynamics
layers=sim.model11.cv12_model.v9.layers
cfg,_=sim.model11.cv12_model.cv4.load_spowl_cfg_and_safety(compile_flag=False,seed=1,lr=3e-4)
ddr=json.loads(DDR_PARAMS_PATH.read_text())
seed=20261222
nblocks=8
permutation=np.random.default_rng(seed).permutation(sorted(sim.train))
groups=permutation[:512].reshape(nblocks,64)
assert len(sim.train)==7953 and len(set(groups.ravel()))==64*nblocks
def freeze(module,sd):
    module.load_state_dict(sd,strict=True)
    return module.requires_grad_(False).eval()
class Scorer:
    def __init__(self,ck,head):
        w=ck['model']
        self.head=head
        assert ck['spec']['gamma_goal']==.99
        self.read=load_for_eval(ck['readout'],'cpu')
        self.next=freeze(ClockDynamics(layers.mlp(546,[512,512],512,act=layers.SimNorm(cfg)),90),
                         {k[len('_dynamics.'):]:v for k,v in w.items() if k.startswith('_dynamics.')})
        def nets(key,n):
            return [freeze(layers.mlp(546,[512,512],n),
                           {k[len(key):]:v[j] for k,v in w.items() if k.startswith(key) and torch.is_tensor(v)})
                    for j in range(5)]
        self.task=nets('task_values.params.',93)
        self.q=nets('_Qs.params.',cfg.num_bins)
        self.risks=nets('cost_values.params.',102)
        self.lam=float(ck['pid_readings']['lambda_eff'])
        self.scale=float(ck['scale']['value'].item())
        assert abs(float(w['lagrange_multiplier'])-self.lam)<.0001
        self.bins=torch.arange(93)
        self.goal_weights=.99**self.bins[:90].float()
        self.mode='fixed_length'
    def predictions(self,z,a,kind,detach=True):
        assert kind=='task_values'
        return torch.stack([m(torch.cat((z,a),-1)) for m in self.task])


    def predict(self,rows):
        x,a,r,y,T=[torch.stack([v[k] for v in rows]) for k in ('x','a','r','y','T')]
        n=len(rows)
        x=x.repeat_interleave(3,0)
        a=a.flatten(0,1)
        valid=T.flatten()>3
        target=.99**(T.flatten()-4).clamp_min(0).float()*(y.flatten()==0)
        actual=r.flatten(0,1)
        actual[~valid]=x[~valid]
        z0=sim.encode(x).clone()
        amp=torch.tensor([[ddr['goal_weight']*np.clip((float(sim.roster[i['mid']]['initial_distance'])-2)/ddr['goal_ramp_m'],0,1)] for i in rows],dtype=torch.float32).repeat_interleave(3,0)
        v,p,_=task_scores(self,sim.encode(actual).clone(),a[:,3])
        out=dict(real_V=v,real_P=p)
        for path in ['record','free']:
            z=z0
            gate=torch.ones_like(z[:,:1])
            pg=torch.zeros_like(gate)
            pc=torch.zeros_like(gate)
            parts=[]
            use=torch.arange(3).repeat(n)
            angle=torch.tensor([q['direction'] for q in rows]).repeat_interleave(3)*np.pi/4
            change=.18*torch.stack([angle.cos(),angle.sin()],1)
            wide=torch.tensor([[q['ax'],q['ay']] for q in rows]).repeat_interleave(3,0)
            def action(z,j):
                if path=='record':return a[:,j]
                act=sim.pi(z,self.head)
                if j==3:return act
                return torch.where((use==2)[:,None],wide,torch.where((use==1)[:,None],(act+change).clamp(-1,1),act))
            for j in range(3):
                act=action(z,j)
                rew,event=self.read(z,act)
                pg+=gate*event[:,1:2]
                pc+=gate*event[:,2:].sum(-1,keepdim=True)
                gate=gate*event[:,:1]
                z=self.next(torch.cat([z,act],1))
                parts.append((rew,event,torch.ones_like(gate,dtype=torch.bool)))
            act=action(z,3)
            v=torch.cat([z,act],1)
            q=tdmath.two_hot_inv(torch.stack([m(v) for m in self.q]),cfg).mean(0)
            risk=torch.stack([m(v)[:,:1].sigmoid() for m in self.risks]).mean(0)
            sg,ps,_=task_scores(self,z,act)
            dr,gg,rr=integrate(parts,torch.ones_like(gate,dtype=torch.bool),torch.ones_like(gate),lambda:(q,sg,risk))
            J=dr+amp*gg-self.scale*self.lam*rr/sim.model11.B_P
            for key,val in dict(V=sg,P=ps,drive=dr,goal=gg,risk=rr,J=J,early_goal=pg,early_risk=pc,
                                safe=pg+gate*ps,d4=(act-a[:,3]).norm(dim=1,keepdim=True)).items():
                out[path+'_'+key]=val
        vals=torch.cat(list(out.values()),1)
        assert vals.shape==(n*3,len(out)) and torch.isfinite(vals).all()
        tab=[]
        for j,vec in enumerate(vals.tolist()):
            o=rows[j//3]
            ok=bool(valid[j])
            data={name:value if ok or (name.startswith('free_') and name not in ['free_V','free_P','free_d4']) else '' for name,value in zip(out,vec)}
            tab.append(dict(mid=o['mid'],scenario=o['scenario'],track=o['track'],t=o['t'],branch=j%3,y=int(y.flatten()[j]),
                T=int(T.flatten()[j]),G=float(target[j]) if ok else '',scale=self.scale,lam=self.lam,amp=float(amp[j]),**data))
        return tab
from locate import find
@torch.no_grad()
def run(arm,k,source,sk,name):
    dest=ROOT/f'diag/{arm}/{k}_{name}.csv'
    rows=get(ROOT/f'heldout/{source}/{sk}.pt')['rows']
    ck=get(find(arm,k))
    env=sim.environment([sim.roster[rows[0]['mid']]],sim.TROOT)
    try:w=sim.install(ck['model'],env.envs[0])
    finally:env.close()
    sc=Scorer(ck,w)
    scores=[]
    for start in range(0,len(rows),64):scores+=sc.predict(rows[start:start+64])
    sim.table(dest,scores)
    print('DIAG',arm,k,name,len(scores),sc.scale,sc.lam)
if __name__=='__main__':
    sim.enforce_strict_fp32(sim.EVAL_SEED,label='diag19')
    torch.set_num_threads(1)
    sim.device='cpu'
    arm=sys.argv[1]; k=int(sys.argv[2])
    run(arm,k,'B1',10000,'fixed')
    if len(sys.argv)>3:run(arm,k,arm,k,'own')
