"""Measure 500k -> 1M changes under identical native traffic and on fixed saved observations."""
from context import *
from diag_env import DiagnoseBatch
from replay import read_state, desc
@torch.no_grad()
def run():
    a=agent()
    replay=read_state(1_000_000)
    fields=replay['buffer']['_storage']['_storage'];f=np.flatnonzero(np.isfinite(fields['reward'].numpy()))
    rng=np.random.default_rng(8981);x=fields['obs'].numpy()[rng.choice(f,8192,replace=False)];del replay
    pi_stats={}
    for step in (1_000_000,500_000):
        a.load(torch.load(RUN/f'checkpoints/step-{step:08d}.pt',mmap=True,weights_only=False,map_location='cpu'))
        rows=[]
        for start in range(0,len(x),128):
            z=a.model.encode(torch.from_numpy(x[start:start+128]).cuda(),None)
            torch.manual_seed(550+start)
            act,pi=a.model.pi(z.repeat(16,1),None)
            sample=act.view(16,-1,2);mu=pi['mean'][:len(z)];sd=pi['log_std'][:len(z)].exp()
            rows.append(torch.cat([mu,sd,sample.std(0)],1).cpu().numpy())
        y=np.concatenate(rows)
        pi_stats[step]=dict(mean_long=desc(y[:,0]),mean_steer=desc(y[:,1]),std_long=desc(y[:,2]),
             std_steer=desc(y[:,3]),mean_sample_sd=y[:,4:].mean(0),prior_mean_saturation=(abs(y[:,:2])>.95).mean(0),
             prior_mean_near_zero=(abs(y[:,:2])<.05).mean(0))
    bg=None;rows=[];scenes=[]
    for offset in range(0,256,16):
        group=IDS[offset:offset+16];e=DiagnoseBatch(CFG['drive_validation_dir'],16,SEED,8,map_ids=group,network=bg,evaluation=True)
        bg=e.network; on=np.ones(16,bool);prev=torch.zeros_like(a.plan_mean);stats=Trips(e)
        try:
            for t in range(90):
                torch.manual_seed(SEED+offset*1000+t)
                act=a.act_batch(e.obs,stats.length==0,True,previous=prev)
                _,r,te,tr=e.step(act,on);stats.observe(e,on)
                for i in np.flatnonzero(on):
                    d=e.data[i,e.targets[i]];v=np.hypot(d[0],d[1]);sv=np.copysign(v,d[0]*np.cos(d[2])+d[1]*np.sin(d[2]))
                    rows.append((group[i],t,sv,act[i,0],act[i,1],np.hypot(d[12],d[13])))
                for i in np.flatnonzero(on&(te|tr)):scenes.append(stats.result(e,i,te[i],tr[i]))
                on&=~(te|tr)
                if not on.any():break
        finally:e.close()
    np.savez_compressed(RAW/'500k-ego.npz',values=np.array(rows),names='map_id t signed_before a_long steer speed'.split())
    atomic_csv(RAW/'500k-scenes.csv',scenes)
    output('prior-epochs.json',pi_stats)
    print('Frozen weights measured',len(scenes),len(rows),flush=True)
if __name__=='__main__':run()
