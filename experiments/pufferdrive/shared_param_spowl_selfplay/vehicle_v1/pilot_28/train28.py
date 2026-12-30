"""Pilot28 scratch loop. No parents, no gating by score, no staged changes."""
from setup28 import *
from net28 import *
from bank28 import Data
from losses28 import update
from collections import Counter
import fcntl,subprocess,signal
os.chdir(HOME)
def log(path,r):
 with (J/'logs'/path).open('a') as f:f.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
def status(k,stage,**extra):
 atom(J/'heartbeat.json',dict(k=k,stage=stage,run=RUN,pid=os.getpid(),when=time.time(),local=time.ctime(),**extra),True)
def startstate():
 env,ag,rep=setup()
 pi,ev=configure(ag,Readouts(546,0.,1.));col=Collector(env)
 path=J/'state/latest.json'
 last=json.loads(path.read_text()) if path.exists() else dict(k=0,file='start.pt')
 st=load(J/'state'/last['file']);k=st['k'];assert st['run']==RUN and k==last['k']
 ag.model.load_state_dict(st['model']);ev.load_state_dict(st['events'])
 assert int(ag.model.actor_update_count)==k
 if k==0:
    assert not ag.optim.state and not ag.pi_optim.state
    assert digest(pi)==json.loads((J/'proof/start.json').read_text())['actor']
    aux=dict(rms=torch.full((2,),1.e-3,device=ag.device),ema=torch.zeros(2,device=ag.device))
 else:
    ag.optim.load_state_dict(st['world_optim']);ag.pi_optim.load_state_dict(st['actor_optim']);ag.scale.load_state_dict(st['scale'])
    aux={q:v.to(ag.device) for q,v in st['aux'].items()}
    assert digest(pi)==last['actor']
 ag.model.eval()
 env.restore(st['env']);col.restore(st['col']);rep.restore(st['replay'])
 base.restore_rng(st['rng'])
 assert rep.num_eps>0
 print('RESTORED SAME RUN',RUN,k,'rows',rep.total_rows,'vram',torch.cuda.memory_allocated()/1e9,flush=True)
 return env,ag,rep,col,pi,ev,aux,k,st.get('follow',{})
def checkpoint(k,env,ag,rep,col,pi,ev,aux,follow):
 assert k%16==0 and int(ag.model.actor_update_count)==k
 for opt in (ag.optim,ag.pi_optim):
    assert all(int(t['step'])==k for t in opt.state.values())
 name=f'early_{k}.pt'
 if k%10000==0:name='rolling_'+str((k//10000)%2)+'.pt'
 st=dict(k=k,run=RUN,model=ag.model.state_dict(),events=ev.state_dict(),aux=aux,
    actor_optim=ag.pi_optim.state_dict(),world_optim=ag.optim.state_dict(),scale=ag.scale.state_dict(),
    env=env.save(),col=col.save(),rng=base.rng_state(),replay=rep.save_state(),follow=follow)
 v=digest(pi);atom(J/'state'/name,st);atom(J/'state/latest.json',dict(file=name,actor=v,k=k,run=RUN),True)
 print('CHECKPOINT',k,v,flush=True)
def getpacket(k,ag,pi,ev):
 v=snapshot(k,ag,pi,ev)
 if not (J/f'packets/{k}.json').exists():
    status(k,'collecting WOMD')
    subprocess.run(['bash','cmd28.sh','packet28.py',str(k)],env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),cwd=HOME,check=True)
 return Data(k,v)
def collect(env,ag,rep,col,pi,k,f):
 world=10000+k+16
 act=np.zeros((env.size,env.cap,2),'f')
 alive=env.active_mask.astype(bool)
 with torch.no_grad():
    x=torch.from_numpy(env.actor_observations()[alive]).to(ag.device)
    raw=pi(x).tanh().cpu().numpy()
    eps=np.random.randn(*raw.shape).astype('f')*np.array([.22,.055],'f')
    act[alive]=np.clip(raw+eps,-1,1)
 u=env.step_all_agents(act,np.ones(env.size,bool))
 col.observe_and_commit(env,act,u,rep,f,world)
 if rep.pending:
    log('cost.jsonl',dict(s=k+1,n=len(rep.pending),mean=float(np.mean(rep.pending))))
    rep.pending.clear()
 return rep.sample_updates(16,world_step=world)
def main():
 lock=(J/'train.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 start=time.time()
 status(0,'loading frozen state of this run')
 env,ag,rep,col,pi,ev,aux,k,follow=startstate()
 f=(J/'logs/episodes').open('a')
 boot=k;bank=None;clock=time.time();q0=k
 try:
    while k<350000:
        if k%16==0 and (J/'STOP').exists():
            if k>boot:checkpoint(k,env,ag,rep,col,pi,ev,aux,follow)
            status(k,'user stop');return
        version=k//1000*1000
        if not bank or bank.k!=version:
            if version==k:bank=getpacket(k,ag,pi,ev)
            else:bank=Data(version,json.loads((J/f'packets/{version}.json').read_text())['actor'])
        if k%16==0:data=collect(env,ag,rep,col,pi,k,f)
        j=k%16;s=k+1
        outcome=rep.pop_outcome(10000+(k//16+1)*16,16-j)
        batch=rep._prepare_batch(data[j])
        if s==1:print('INPUT',[(z.shape,z.dtype) for z in batch[:-1]],'actor',digest(pi),flush=True)
        stats,ids,counts=update(ag,pi,ev,batch,outcome,bank,s,aux)
        z=torch.stack(list(stats.values())).cpu().tolist()
        assert all(maths.isfinite(v) for v in z),(s,z)
        row=dict(s=s,bank=version,mc=outcome is not None,n=counts,**dict(zip(stats,z)))
        if s==1:
            assert all(row[key]>0 for key in ['pair','wm_action_grad','N_h','K_h','path_h','local_h','delta_head','delta_enc','change'])
            assert row['shadow_error']<5e-4
            atom(J/'proof/first.json',dict(**row,actor_after=digest(pi),raw_records=ids),True)
        k=s
        log('steps.jsonl',row)
        log('samples.jsonl',dict(s=s,ids=ids))
        for grp,m,_,orig in ids:
            if grp=='N' and m not in follow and row.get('N_h',0.)>0:
                follow[m]=dict(step=s,base=version,source=orig)
                log('first.jsonl',dict(m=m,**follow[m]))
        if s in (1,2,16,32,boot+1) or s%100==0 or time.time()-clock>55:
            info=dict(seconds=round(time.time()-start,1),sps=round((s-q0)/max(.01,time.time()-clock),4),max_gb=round(torch.cuda.max_memory_allocated()/1e9,2),last=row)
            status(s,'training',**info);print('TRAIN',s,info,flush=True);clock=time.time();q0=s
        if k%1000==0:
            # Follow-ups are indexed to the frozen collection version. Keep true lags.
            due={m:[k-v['step'],v['step'],v['base']] for m,v in follow.items() if k-v['base'] in (1000,5000,10000)}
            if k==350000:snapshot(k,ag,pi,ev)
            atom(J/f'eval/due_{k}.json',due,True)
        if k==boot+16 or k in (16,256,2000) or k%10000==0:
            f.flush();checkpoint(k,env,ag,rep,col,pi,ev,aux,follow)
        if k==350000:
            atom(J/'proof/final.json',dict(k=k,run=RUN,sha=digest(pi),safety_and_task_count=k),True)
            status(k,'trained')
 finally:f.close();env.close()
if __name__=='__main__':main()
