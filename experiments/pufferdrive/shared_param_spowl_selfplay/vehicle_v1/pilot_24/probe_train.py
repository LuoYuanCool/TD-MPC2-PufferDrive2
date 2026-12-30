"""Three independently initialized diagnostic runs, continuous optimizer within each arm."""
from sim24 import *
from plan24 import axis_params,transport
from torch.nn import functional as F
def raw(z,w):
    for key in ['_pi.0','_pi.1']:z=F.mish(s.ln(s.lin(z,w,key),w,key))
    return s.lin(z,w,'_pi.2')
def norm(v):return torch.stack([t.norm() for t in v]).norm()
def two(x):return x.reshape(8,8,2).mean(1).mean(0)
def train():
    mutex=lock('p0train')
    freeze('p0train',['probe_train.py','sequence24.py','fast/probe/batches.csv','fast/probe/batches.pt','evidence/probe_data.json'])
    info=rd('evidence/probe_data.json');p=get('fast/parent.pt')
    assert info['batch']==sha('fast/probe/batches.pt') and info['init']==digest(with_plan(p))
    data=get('fast/probe/batches.pt')
    init(p,False);s.device='cuda';install_cpu(s,p,False)
    with torch.no_grad():
        x,y,yy,mask=map(lambda t:torch.cat(t,0).cuda(),zip(*data['batches']))
        latent=torch.cat([s.encode(chunk) for chunk in x.split(512)],0)
        init_raw=raw(latent,s.m)
        bg=latent[::512]
        bg0=raw(bg,s.m)
    for arm in 'ABC':
        f=Path('fast/probe')/arm;f.mkdir(exist_ok=True)
        if (f/'done.json').exists():continue
        planned=arm!='A'
        w={k:v.cuda().clone().requires_grad_(not planned) for k,v in p.items() if k.startswith('_pi.')}
        plan=newplan('cuda')
        params=list(plan.parameters()) if planned else list(w.values())
        opt=torch.optim.Adam(params,lr=.0003)
        loc=f/'progress.pt';start=0;log=[]
        if loc.exists():
            ck=get(loc);opt.load_state_dict(ck['optim']);start=ck['i'];log=ck['log']
            if planned:plan.load_state_dict(ck['weights'])
            else:
                for k,v in w.items():v.data.copy_(ck['weights'][k])
        def pred(z):
            o=raw(z,w);mu=o[:,:2].tanh()
            return (transport(mu,plan(z)[0]) if planned else mu),o[:,2:]
        for i in range(start,512):
            sub=slice(i*64,i*64+64);z=latent[sub];t=y[sub];o=raw(z,w)
            opt.zero_grad(set_to_none=True)
            if planned:
                now,nxt,a=plan.supervised(z,o,t,yy[sub],mask[sub])
                loss=two(now)+(.25 if arm=='C' else 0.)*two(nxt)
                loss.sum().backward()
                groups=[axis_params(plan,j) for j in (0,1)]
                gs=[torch.nn.utils.clip_grad_norm_(g,20/math.sqrt(2),error_if_nonfinite=True) for g in groups]
                gp=[norm([v.grad for v in plan.p[j].parameters()]) for j in (0,1)]
                gr=[norm([plan.read[j].weight.grad]) for j in (0,1)]
            else:
                a=o[:,:2].tanh();loss=two(F.smooth_l1_loss(a,t,beta=.05,reduction='none'))
                parts=[torch.autograd.grad(loss[j],params,retain_graph=j==0) for j in range(2)]
                gs=[norm(part) for part in parts]
                for v,xx,yy0 in zip(params,*parts):
                    v.grad=xx*(20/math.sqrt(2)/(gs[0]+1e-6)).clamp_max(1)+yy0*(20/math.sqrt(2)/(gs[1]+1.e-6)).clamp_max(1)
                assert not w['_pi.2.weight'].grad[2:].any() and not w['_pi.2.bias'].grad[2:].any()
                gp=gr=[0.,0.]
            before=torch.nn.utils.parameters_to_vector(params).detach()
            opt.step()
            with torch.no_grad():
                after,sc=pred(z);ba,bs=pred(bg)
                gain=abs(a-t)-abs(after-t)
                e=(abs(a-t)>.1)&(abs(a)==1)
                row=dict(i=i+1,arm=arm,dp=float((torch.nn.utils.parameters_to_vector(params)-before).norm()),scale_drift=float((bs-bg0[:,2:]).abs().mean()),bg_long=float((ba-bg0[:,:2].tanh()).abs()[:,0].mean()),bg_steer=float((ba-bg0[:,:2].tanh()).abs()[:,1].mean()),valid=int(mask[sub].sum()))
                for j,key in enumerate(('long','steer')):
                    row.update({key+'_'+n:float(v) for n,v in dict(loss=loss[j],pre=gs[j],post=min(float(gs[j]),20/math.sqrt(2)),plan=gp[j],read=gr[j],gain=gain[:,j].mean(),action=(after[:,j]-a[:,j]).abs().mean(),sat=e[:,j].sum(),sat_gain=(e[:,j]&(gain[:,j]>1.e-6)).sum(),worse=(gain[:,j]<-1.e-6).sum()).items()})
                assert math.isfinite(row['dp']) and row['dp']>0
                log.append(row)
            if (i+1)%32==0:
                if (i+1)%256==0:
                    st=dict(p,**{k:v.detach().cpu() for k,v in w.items()})
                    if planned:st.update({'_plan.'+k:v.cpu() for k,v in plan.state_dict().items()})
                    else:
                        for k in ['_pi.2.weight','_pi.2.bias']:assert torch.equal(st[k][2:],p[k][2:])
                    save(f/f'{i+1}.pt',dict(arm=arm,k=i+1,model=st,version=digest(st),batch=info['batch'],optimizer=opt.state_dict()))
                save(loc,dict(i=i+1,optim=opt.state_dict(),weights=plan.state_dict() if planned else w,log=log))
                print(arm,i+1,row['dp'],time.ctime())
        assert len(log)==512 and all(int(st['step'])==512 for st in opt.state.values())
        if planned:assert sum(v['long_plan']>0 and v['steer_plan']>0 for v in log)>=510
        s.table(Path('tables')/f'P0_{arm}.csv',log)
        write(f/'done.json',dict(arm=arm,updates=512,versions=[sha(f/f'{i}.pt') for i in (256,512)],batch=info['batch']))
if __name__=='__main__':train()
