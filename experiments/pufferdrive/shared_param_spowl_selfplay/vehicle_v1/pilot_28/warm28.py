from setup28 import *
from net28 import *
def start(log):
 env,ag,rep=setup()
 pi,ev=configure(ag,Readouts(546,0.,1.))
 col=Collector(env)
 initial=[digest(m) for m in (ag.model,pi,ev)]
 assert not ag.optim.state and not ag.pi_optim.state and rep.total_rows==0
 print('P28 step 0',initial,'buffer capacity',rep.capacity,flush=True)
 v=snapshot(0,ag,pi,ev)
 for i in range(625):
    active=env.active_mask.astype(bool);a=np.zeros((env.size,env.cap,2),'f')
    a[active]=np.random.uniform(-1,1,(active.sum(),2))
    u=env.step_all_agents(a,np.ones(env.size,bool))
    col.observe_and_commit(env,a,u,rep,log,(i+1)*16)
 assert initial==[digest(m) for m in (ag.model,pi,ev)] and not ag.optim.state and not ag.pi_optim.state
 assert not rep.queue and not rep.pending and rep.num_eps
 x=env.actor_observations()[env.active_mask.astype(bool)]
 with torch.no_grad():
    g=pi(torch.from_numpy(x).cuda()).tanh().cpu();p=load(J/'actors/0.pt')['model'](torch.from_numpy(x)).tanh()
    err=(g-p).abs().max().item();assert err<1e-4,err
 proof=dict(run=RUN,k=0,hashes=initial,actor=v,steps=10000,no_pre_fit=True,episodes=rep.num_eps,rows=rep.total_rows,CPU_error=err,loaded_prior_weights=False,device=str(rep._storage_device),optimizers_empty=True)
 print(proof,flush=True)
 atom(J/'proof/start.json',proof,True)
 return env,ag,rep,col,pi,ev
if __name__=='__main__':
 with (J/'logs/episodes.0').open('w') as f:
    e,a,r,c,p,v=start(f)
 try:
    st=dict(run=RUN,k=0,model=a.model.state_dict(),events=v.state_dict(),replay=r.save_state(),env=e.save(),col=c.save(),rng=base.rng_state())
    atom(J/'state/start.pt',st)
    print('ZERO READY',flush=True)
 finally:e.close()
