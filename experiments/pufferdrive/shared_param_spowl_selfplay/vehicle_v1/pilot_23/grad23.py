"""D: no optimizer step. Clone the actual Adam moments for every deletion on the same post-WM point."""
import os,sys,json,csv,hashlib,time,fcntl
from pathlib import Path
from train import create_agent,base,restore_agent,route_spec
from extra20 import norm
from proof import Shadow,flat,cos
from torch.func import functional_call
import torch,numpy as np
import torch.nn.functional as F
from lock23 import verify,freeze,read,sha
root=Path(__file__).resolve().parent
os.chdir(root)
lock=open('logs/grad.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
assert os.environ['MODE']=='D' and not Path('p0_gate.json').exists()
verify()
def get(f):return torch.load(f,map_location='cpu',weights_only=False,mmap=True)
def table(f,rr):
    with open('tables/'+f+'.csv','w') as h:
        t=csv.DictWriter(h,fieldnames=list(rr[0]));t.writeheader();t.writerows(rr)
def state(w):return {'_pi.'+k:v.cpu() for k,v in zip(names,w,strict=True)}
def dist(a,b):return float((flat(a)-flat(b)).norm())
def cc(x):return [a.cuda() for a in x]
def tensor(v):return torch.tensor(v,device='cuda').reshape(1,-1)
base.enforce_strict_fp32(1,label='Pilot23/D')
p=get('bulk/parent/resume-00100000.pt');pt=get('bulk/point.pt')
ag,_,_=create_agent(p['native_layout'],'D',seed=1,compile_flag=False)
owner=restore_agent(ag,route_spec('D'),p)
net=ag.model
assert all(torch.equal(pt['model'][k],v) for k,v in p['model'].items() if k.startswith('_pi.'))
for name in ('_encoder','_pi'):
    getattr(net,name).load_state_dict({k[len(name)+1:]:v for k,v in pt['model'].items() if k.startswith(name+'.')})
net.train()
net.target_task_values.eval();net.target_cost_values.eval()
pi=net._pi;names=[k for k,_ in pi.named_parameters()];params=list(pi.parameters())
shadow=Shadow(ag.pi_optim,params)
for z,v in zip(shadow.state,pt['optim']['state'].values(),strict=True):
    assert int(z['step'])==100000 and all(torch.equal(z[k].cpu(),v[k]) for k in v)
baseg,keep=cc(pt['base']),cc(pt['keep'])
cap=.1*norm(baseg)
def calc(g=None,factor=None):
    h=[t.clone() for t in baseg]
    f=None
    if g is not None:
        f=(cap/norm(g).clamp_min(1.e-10)).clamp(max=1.) if factor is None else factor
        torch._foreach_add_(h,torch._foreach_mul(g,f))
    torch._foreach_add_(h,keep)
    return shadow.calc(h)[0],h,f
@torch.no_grad()
def enc(x):return net.encode(tensor(x),None).detach()
@torch.no_grad()
def act(w,z):return functional_call(pi,dict(zip(names,w,strict=True)),(z,))[0,:2].tanh()
def gradients(z,y):
    a=pi(z);mu=a[:,:2].tanh()
    l=F.smooth_l1_loss(mu,y,beta=.05,reduction='none')
    gx,gy=[[v*.5 for v in torch.autograd.grad(l[0,j],params,retain_graph=True)] for j in (0,1)]
    g=list(torch.autograd.grad(F.smooth_l1_loss(mu,y,beta=.05),params))
    assert dist(g,torch._foreach_add(gx,gy))<2e-5*max(1.,float(norm(g)))
    return a[0,:2].detach(),mu[0].detach(),(gx,gy),g
off=calc()[0]
sample=next(i for i in get('bulk/Common/pairs/100000.pt')['pairs'] if i['id']==read('evidence/point.json')['ids'][0])
z=enc(sample['x'][-1]);assert torch.equal(z,pt['z'].cuda())
a,mu,sep,g=gradients(z,pt['target'].cuda())
w,full,f=calc(g)
assert dist(full,cc(pt['F']))==0.
print('F pre-Adam, exact reproduction, base/keep/cap',float(norm(baseg)),float(norm(keep)),float(cap))
if 'smoke' in sys.argv:sys.exit(0)
freeze('evidence/D_code.json',{f:sha(f) for f in ['grad23.py','evidence/locked_selection.json','bulk/point.pt','bulk/actor_demo.pt']})
assert not Path('evidence/D_adam.json').exists()
demos={d['map_id']:d for d in get('bulk/actor_demo.pt')}
loc={r['id']:r['source'] for r in csv.DictReader(open('tables/native.csv'))}
def rec(i):return next(r for r in get(loc[i]) if r['id']==i)
rows=[];common=[];models={'off':state(off)}
for d in read('evidence/A.json'):
    m=d['map_id'];t=d['t'];a0=rec(d['A0']);a1=rec(d['A1']);b=rec(d['auto'])
    assert np.array_equal(a0['x'][t],a1['x'][t])
    old=enc(a1['x'][t]);obs={'old':old}
    patients={'A0':(old,a0['a'][t]),'A1':(old,a1['a'][t])}
    if m in demos:
        v=demos[m];q=v['q']
        assert not v['permit_value'] and not v['permit_train'] and np.array_equal(v['x'],b['x'][q])
        obs['entry']=enc(v['x'])
        patients['R']=(obs['entry'],v['target'])
    elif d['L']>1 and b['T']>d['e']+min(d['L']-1,3):obs['entry']=enc(b['x'][d['e']+min(d['L']-1,3)])
    tests={'off':off}
    for method,(z,y) in patients.items():
        target=tensor(y)
        raw,mu,sep,g=gradients(z,target);w,h,f=calc(g);w2=calc(g)[0]
        tests[method]=w
        models[str(m)+'_'+method]=state(w)
        a=act(w,z);ao=act(off,z);noise=dist(w,w2);eps=(a-act(w2,z)).abs()
        for j,axis in enumerate(['long','steer']):
            solo=sep[j];other=sep[1-j];minus=calc(other,f)[0];refit=calc(other)[0]
            ma=act(minus,z);ra=act(refit,z)
            yj=target[0,j];err=float(abs(yj-mu[j]));gain=float(abs(yj-ao[j])-abs(yj-a[j]))
            direct=float(abs(yj-ma[j])-abs(yj-a[j]));recap=float(abs(yj-ra[j])-abs(yj-a[j]))
            move=dist(w,minus);tol=max(1.e-6,5*float(eps[j]));ptol=max(1.e-9,5*noise)
            normj=float(norm(solo));df=float(1.-mu[j].square())
            assert np.isfinite([gain,move,normj,direct,df]).all()
            rows.append(dict(map_id=m,scenario_id=d['scenario_id'],track_id=d['track_id'],focus=d['focus'],S=d['S'],F=d['F'],method=method,axis=axis,first=1,uses=1,L=d['L'],source=d['source'],raw=float(raw[j]),action=float(mu[j]),target=float(yj),error=err,deriv=df,large=int(err>.1),sat=int(df==0. and abs(float(mu[j]))==1.),grad=normj,shared_grad=float(norm(solo[:-2])),cos=cos(*sep),angle=float(np.degrees(np.arccos(np.clip(cos(*sep),-1,1)))) if min(float(norm(v)) for v in sep)>0 else '',factor=float(f),applied=float(f)*normj,base=float(norm(baseg)),keep=float(norm(keep)),total=float(norm(h)),adam=dist(w,shadow.p),joint_dp=dist(w,off),axis_dp=move,refit_dp=dist(w,refit),shared_dp=dist(w[:-2],minus[:-2]),off=float(ao[j]),on=float(a[j]),deleted=float(ma[j]),recapped=float(ra[j]),gain=gain,direct=direct,recap=recap,cross=float(a[1-j]-ma[1-j]),noise=float(eps[j]),param_noise=noise,tol=tol,ptol=ptol,pass_axis=int(normj>0 and move>ptol and dist(w,off)>ptol and min(gain,direct)>tol)))
    for at,z0 in obs.items():
        for method,ww in tests.items():
            aa=act(ww,z0);ref=act(off,z0)
            for reference,(zs,y) in patients.items():
                if zs is not z0:continue
                for j,ax in enumerate(['long','steer']):
                    common.append(dict(map_id=m,obs=at,update=method,axis=ax,reference=reference,target=float(y[j]),off=float(ref[j]),action=float(aa[j]),gain=float(abs(ref[j]-y[j])-abs(aa[j]-y[j]))))
assert all(int(st['step'])==100000 for st in ag.pi_optim.state.values())
table('axis',rows);table('common',common)
torch.save(models,'bulk/adam.tmp');Path('bulk/adam.tmp').replace('bulk/adam.pt')
freeze('evidence/D_adam.json',dict(files={f:sha(f) for f in ['bulk/adam.pt','tables/axis.csv','tables/common.csv']},adam=100000,submitted=0,F_max_error=0.,maps=len(demos),models=len(models)))
print('D_ADAM',len(demos),len(rows),len(models))
