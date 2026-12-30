"""Spatial traces of two fixed, recorded pairs used in the result report."""
from roll07 import ROOT,old,load,cases,torch,np,csv
ag,cfg,_=load('ema')
data=cases()
with (ROOT/'examples.csv').open('w',newline='') as f,torch.inference_mode():
    w=csv.writer(f)
    w.writerow(['mid','anchor','j','step','x','ypos','goal_x','goal_y','target_radius','done','outcome'])
    for mid,t0 in [(9572,5),(5920,20)]:
        ref,tape,goal=data[mid]
        env=old.env05.VehicleEnv(cfg.drive_validation_dir,2,old.EVAL_SEED,1,map_ids=[mid,mid],evaluation=True,condition_mode='default',route='Global')
        live=np.ones(2,bool)
        try:
            for i,j in enumerate([0,33]):
                w.writerow([mid,t0,j,0,*env.motion()[i,:2],*goal,2,False,''])
            for t in range(90):
                if not live.any():break
                a=np.zeros((2,env.cap,2),np.float32)
                if t<t0:
                    a[:,0]=tape[t]
                elif t<t0+10:
                    a[0,0]=tape[t]
                    a[1,0]=[1.,-1.]
                else:
                    x=env.actor_observations()[live,0]
                    z=ag.model.encode(torch.as_tensor(x,device=ag.device),None)
                    a[live,0]=ag.model._pi(z).chunk(2,-1)[0].tanh().cpu().numpy()
                out=env.step_all_agents(a,live)
                hit=out['events'][:,0]
                done=live&((hit>0)|out['terminated'][:,0].astype(bool)|out['truncated'][:,0].astype(bool))
                for i,j in enumerate([0,33]):
                    if not live[i]: continue
                    y=int(hit[i]) or (0 if out['reached'][i,0] else 3)
                    w.writerow([mid,t0,j,t+1,*out['motion'][i,:2],*goal,2,done[i],y if done[i] else ''])
                    if done[i]: print(mid,j,t+1,y)
                live&=~done
        finally:env.close()
