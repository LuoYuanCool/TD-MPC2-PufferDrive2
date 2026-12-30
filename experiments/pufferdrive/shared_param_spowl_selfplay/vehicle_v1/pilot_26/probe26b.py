"""Read-only frozen Actor, 48 fixed train-side maps. No samples sent to the learner."""
from base26 import *
import subprocess
from copy import deepcopy
folder=root/'eval/probes'
folder.mkdir(exist_ok=True,parents=True)
points=(1000,10000,50000,100000,140000,200000,250000,300000,310000,330000,350000)
def worlds(k):
 from sim26 import drive,sample,init,ident,eq
 st=online(k);init(st)
 ids=sorted(roster()[1]);base=drive([sample(m) for m in ids])
 again=drive([sample(m) for m in ids[::-1]])[::-1]
 assert all(eq(a,b) for a,b in zip(base,again))
 trials=[];labels=[]
 for r in base:
    m=r['m'];t=5
    if r['T']<=t+3:continue
    for axis,eps in enumerate((.30,.08)):
        for sign in (-1,1):
            a=r['a'][t:t+3].copy();a[0,axis]=a[0,axis]*(1-eps)+eps*sign
            for n in [1,3]:
                trials.append(sample(m,t,n,'fixed',a[:n]))
                labels.append((m,t,n,axis,sign))
 out=drive(trials)
 rows={r['m']:r for r in base}
 for (m,t,n,axis,sign),r in zip(labels,out):
    assert np.array_equal(r['x'][:t+1],rows[m]['x'][:t+1]) and np.array_equal(r['a'][:t],rows[m]['a'][:t])
    r.update(axis=axis,sign=sign,n=n)
 p=folder/f'{k}.roll.pt'
 save(p,dict(step=k,run=RUN,version=digest(st),base=rows,branches=out))
 print('FORKS',k,len(ids),len(out))
@torch.no_grad()
def check(k):
 from pilot_model import create_agent,cv4,task_scores,safety_members,integrate
 from C_v11.readout import load_for_eval
 from core26 import control_next
 from common import math as tdmath
 cv4.base.enforce_strict_fp32(20261119,label='P26B/diagnostics')
 st=online(k);ck=get(root/f'restore/{k}.pt')
 assert ck['gradient_updates']==k and ck['run']==RUN
 ag,_,_=create_agent(ck['layout'],'D',seed=1,compile_flag=False)
 ag.ec=deepcopy(ag.model._encoder);ag.ec.load_state_dict(ck['ec']);ag.load(ck)
 ag.model.eval();ag.ec.eval()
 assert digest(st)==digest(deploy(ag))
 q=get(folder/f'{k}.roll.pt');assert q['version']==digest(st)
 tensor=lambda a:torch.as_tensor(a,device=ag.device)
 read=load_for_eval(ck['readout'],ag.device)
 m=tensor(ck['bridge']['M']);b=tensor(ck['bridge']['b'])
 def pi(c):return ag.model._pi(c)[...,:2].tanh()
 def pred(xx,aa):
    w=ag.model.encode(tensor(xx),None);c=ag.ec['state'](tensor(xx));a=tensor(aa)
    scores=[];act=[];seq=[]
    for t in range(a.size(1)):
        r,e=read(w,a[:,t]);nxt=ag.model.next(w,a[:,t],None);alive=ag.before_deadline(nxt)
        c=control_next(c,w,nxt,m,b);w=nxt;u=pi(c)
        act.append(u.cpu().numpy());seq.append((r,e,alive))
        if t in [0,2]:
            def query():
                drive=tdmath.two_hot_inv(ag.model.Q(w,u,None,return_type='all'),ag.cfg).mean(0)
                return drive,task_scores(ag,w,u)[0],safety_members(ag,w,u,detach=True)[0].mean(0)
            scores.append(torch.cat(integrate(seq,torch.ones_like(alive),torch.ones_like(alive),query),-1).cpu().numpy())
    return act,scores
 base=list(q['base'].values())
 allx=np.vstack([r['x'] for r in base]);aa=np.vstack([r['a'] for r in base])
 z=ag.ec['state'](tensor(allx));assert torch.equal(z[:,-1],tensor(allx[:,-2])) and np.all(allx[:,1121:1124]==1)
 xcpu=deepcopy(ag.ec['state']).cpu();pcpu=deepcopy(ag.model._pi).cpu()
 # Same width as the independent CPU deployment worker.
 def native_cpu(x):
    a=torch.tensor(x);pad=torch.zeros((-len(x)%32,1126));v=torch.cat([a,pad])
    return torch.cat([pcpu(xcpu(t))[:,:2].tanh() for t in v.split(32)])[:len(a)].numpy()
 cpu=native_cpu(allx);gpu=pi(z).cpu().numpy()
 pack=dict(k=k,version=digest(st),bridge=ck['bridge']['version'],maps=len(base),samples=len(aa),
     cpu_max=float(abs(cpu-aa).max()),gpu_max=float(abs(gpu-aa).max()),gpu_mean=abs(gpu-aa).mean(0).tolist(),
     replay_outcome_exact=len(base),terminal=[dict(m=r['m'],T=r['T'],y=r['y'],trace=r['hash']) for r in base])
 assert np.array_equal(cpu,aa),pack['cpu_max']
 fixed=list(get(root/'packets/watch.pt').values())
 for group,examples in [('fixed',fixed),('on_policy',base)]:
    windows=[(r,i) for r in examples for i in range(r['T']-3)]
    x=np.stack([r['x'][i] for r,i in windows]);a=np.stack([r['a'][i:i+3] for r,i in windows])
    acts,_=pred(x,a);report={}
    for h in (1,3):
        actual=pi(ag.ec['state'](tensor(np.stack([r['x'][i+h] for r,i in windows])))).cpu().numpy()
        f=acts[h-1];diff=abs(f-actual)
        report[h]=dict(n=len(f),mae=diff.mean(0).tolist(),opposite=int((f[:,0]*actual[:,0]<-.81).sum()),
                steering=int((diff[:,1]>.1).sum()),sat=(abs(actual)>=.999).sum(0).tolist())
    pack[group]=report
 details=[]
 for n in (1,3):
    br=[r for r in q['branches'] if r['n']==n]
    if not br:continue
    acts,scores=pred(np.stack([r['x'][5] for r in br]),np.stack([np.concatenate([r['a'][5:6],q['base'][r['m']]['a'][6:5+n]]) for r in br]))
    for i,r in enumerate(br):
        details.append(dict(m=r['m'],axis=r['axis'],sign=r['sign'],n=n,T=r['T'],y=r['y'],trace=r['hash'],
           action=r['a'][5].tolist(),pred=acts[-1][i].tolist(),actual=r['a'][5+n].tolist() if r['T']>5+n else None,
           score=scores[-1][i].tolist()))
 pack['trials']=details
 write(folder/f'{k}.json',pack);print('PROBE',k,pack['cpu_max'],pack['gpu_max'],pack['on_policy'])
if __name__=='__main__':
 if len(sys.argv)>1:globals()[sys.argv[1]](int(sys.argv[2]))
 else:
    guard=lock('probe')
    for k in points:
        if (folder/f'{k}.json').is_file():continue
        while not (root/f'snap/{k}.pt').is_file() or k==350000 and not (root/'proof/final.json').exists():
            if (root/'STOP').exists():sys.exit(0)
            time.sleep(45)
        for mode in ('worlds','check'):
            if mode=='worlds' and (folder/f'{k}.roll.pt').exists():continue
            env=dict(os.environ)
            if mode=='worlds':env['CUDA_VISIBLE_DEVICES']=''
            subprocess.run(['bash','cmd26.sh','probe26b.py',mode,str(k)],cwd=HOME,env=env,check=True)
