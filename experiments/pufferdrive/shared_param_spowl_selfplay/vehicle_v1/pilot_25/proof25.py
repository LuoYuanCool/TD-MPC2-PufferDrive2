"""Independent audit of committed step 100001. No learner imports, optimizer, environment or model writes."""
from pathlib import Path
import torch, math, json
import torch.nn.functional as F
torch.backends.cuda.matmul.allow_tf32=False
torch.set_float32_matmul_precision('highest')
def saved(path):return torch.load(path,weights_only=False,mmap=True,map_location='cpu')
def rd(f):return json.loads(Path(f).read_text())
def flat(items):return torch.cat([v.flatten() for v in items])
parent=saved(rd('preregistration.json')['parent'])
opt=parent['policy_optimizer'];hp=opt['param_groups'][0]
assert hp['weight_decay']==0 and not hp['amsgrad']
g=hp['params'];assert len(g)==10
params={k:v for k,v in parent['model'].items() if k.startswith('_pi.')}
def forward(x,theta):
    p=[v.view_as(u) for u,v in zip(params.values(),theta.split([w.numel() for w in params.values()]))]
    for i in [0,4]:
        x=F.mish(F.layer_norm(F.linear(x,p[i],p[i+1]),(512,),p[i+2],p[i+3]))
    return F.linear(x,p[8],p[9])
def restrict(h):
    t=h.clone();t[-2:]=0;t[-1028:-4]=0
    return t
def delta(x,y):return float((x-y).norm())
def verify(arm):
    d=Path(arm)
    W=saved(d/'fast/first_witness.pt')
    log=rd(d/'evidence/first.json')
    o=saved(d/'fast/online/100001.pt')
    assert o['sha']==log['policy_hash'] and torch.equal(flat(o['model'][k] for k in params),W['final'])
    assert torch.equal(W['theta0'],flat(params.values()))
    for i,h in zip(g,W['state']):
        assert int(h['step'])==100000 and all(torch.equal(h[v],opt['state'][i][v]) for v in ['step','exp_avg','exp_avg_sq'])
    a,b=hp['betas']
    t=W['theta0'].double()
    def adam(grad):
        x=grad.double();m=flat(opt['state'][p]['exp_avg'] for p in g).double();v=flat(opt['state'][p]['exp_avg_sq'] for p in g).double()
        ut=(a*m+(1-a)*x)/(1-a**100001);vt=(b*v+(1-b)*x.square())/(1-b**100001)
        return t-hp['lr']*ut/(vt.sqrt()+hp['eps'])
    raw=adam(W['grad']);res=delta(raw.float(),W['R']);assert res<1e-6
    x=W['z'].cuda();u=W['P'].cuda();y=W['labels'].cuda()
    plan=rd(d/'fast/pairs/100000.schedule.json')[0]['items']
    wt=torch.tensor([z['weight'] for z in plan],device='cuda')
    valid=(torch.arange(8,device='cuda')[None]<torch.tensor([len(z['times']) for z in plan],device='cuda')[:,None])
    def per(v):
        return ((v.view(8,8)*valid).sum(1)/valid.sum(1)*wt).mean()
    if arm=='P25A':
        theta=W['theta0'].cuda().requires_grad_()
        mu=forward(x[:64],theta)[:,:2]
        losses=[per(F.binary_cross_entropy_with_logits(2*mu[:,0],(y[:64,0]+1)*.5,reduction='none')),per(F.smooth_l1_loss(mu[:,1].tanh(),y[:64,1],beta=.05,reduction='none'))]
        gg=W['common'].cuda()
        for j,L in enumerate(losses):
            h=restrict(torch.autograd.grad(L,theta,retain_graph=j==0)[0])
            assert abs(float(h.norm())-log['axis'][j]['g'])<1e-5
            gg=gg+h*min(1.,log['axis'][j]['cap']/h.norm())
        rec=delta(gg.cpu(),W['grad'])
        assert rec<1e-6 and torch.equal(W['R'],W['final'])
        assert delta(adam(W['common']).float(),W['P'])<1e-6
        mode='BCE+Huber'
    else:
        assert torch.equal(W['grad'],W['common'])
        assert torch.equal(W['theta0'],W['P']) and log['alpha']==0
        pick=log['search']['choices'][log['search']['selected']]
        assert pick['name']=='M' and pick['valid']
        theta=u.detach().requires_grad_()
        m=forward(x,theta)[:64];target=y[:64]
        mu=m[:,:2];act=mu.tanh()
        sigma=(-4+6*m[:,2:].tanh()).exp().detach()
        edge=torch.maximum(torch.tensor(math.atanh(.999),device='cuda'),math.atanh(.98)+2*sigma)
        eligible=(act.abs()>=.999)&(act*target>0)&((act-target).abs()<=.05)&valid.flatten()[:,None]
        h=((mu.abs()-edge).relu()*eligible).reshape(8,16)
        val=h.max(dim=1).values
        loss=F.smooth_l1_loss(val[val>0],torch.zeros_like(val[val>0]))
        grad=restrict(torch.autograd.grad(loss,theta)[0])
        pred=theta+W['R'].sub(W['theta0']).norm().cuda()*pick['factor']*(.1*(-grad/grad.norm()))
        rec=delta(pred.detach().cpu(),W['final'])
        assert rec<1e-6
        mode='M'
    def policy(t):return forward(x,t.cuda())[:,:2].tanh()
    da=float((policy(W['final'])-policy(W['P'])).abs().max())
    assert abs(da-log['aux_da'])<1e-5 and da>1e-6
    return dict(arm=arm,mode=mode,parent_moments_exact=True,online_matches_final=True,adam64_unrounded_l2=delta(raw,W["R"]),adam64_round_to_storage_error_l2=res,independent_grad_A_or_final_B_error_l2=rec,dp=delta(W['P'],W['final']),da=da,theta=o['sha'])
wa,wb=[saved(w+'/fast/first_witness.pt') for w in ('P25A','P25B')]
for k in ['theta0','x','z','noise','common','labels']:assert torch.equal(wa[k],wb[k])
assert torch.equal(wa['P'],wb['R'])
values=[verify(w) for w in ('P25A','P25B')]
print(values)
Path('evidence/independent_step1.json').write_text(json.dumps(values,indent=2))
