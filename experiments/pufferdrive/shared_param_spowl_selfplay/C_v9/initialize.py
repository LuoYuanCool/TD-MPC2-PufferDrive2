"""Paired safety-only initial fits. No optimizer from an old symlog output is reused."""
from time import perf_counter
import torch
import numpy as np
from cv9_model import ROOT,PARENT,cv4,create_agent,mc_targets,errors,options,safety_members
from cv9_replay import complete_parent
base=cv4.base

def run():
    base.enforce_strict_fp32(1,label='C_v9/shared initialization')
    s=torch.load(PARENT,mmap=True,weights_only=False,map_location='cpu')
    r=s['replay']
    assert s['group']=='D' and s['gradient_updates']==200000 and not r['outcome_queue']
    ids,y,g0,lengths=complete_parent(r)
    window=g0[-options['pid_vehicles']:]
    cal=dict(b_Q=float(window.mean(dtype=np.float64)),b_P=float((window>0).mean()),vehicles=len(window),
             short=int((lengths[-len(window):]<3).sum()),any_incident=int((window>0).sum()),
             all_complete_fifo=dict(n=len(g0),short=int((lengths<3).sum()),b_Q=float(g0.mean()),b_P=float((g0>0).mean())),
             history='Most recent completed first lives at D200K. No minimum length. Native event on action row j+1.')
    base.atomic_write_json(ROOT/'configs/calibration.json',cal)
    print(cal,flush=True)
    # Freeze a preselected, uniformly shuffled sequence of valid training actions.
    n=options['init_batch']*options['init_updates']
    sel=np.random.default_rng(options['init_seed']).permutation(len(ids))[:n]
    index=torch.from_numpy(ids[sel])
    g=torch.from_numpy(y[sel]).view(-1,1).cuda()
    initial=np.cumsum(lengths)-lengths
    f=r['fields']
    def inputs(ix):
        return (torch.cat([f[k][ix] for k in ('obs','condition','task_clock')],-1).cuda(),
                f['action'][(ix+1)%r['capacity']].cuda())
    cfgs={}
    for group,family in [('A','direct'),('B','factor')]:
        out=ROOT/'artifacts'/f'init_{family}.pt'
        if out.exists():
            cfgs[family]=torch.load(out,map_location='cpu',weights_only=False)['summary']
            continue
        ag,cfg,_=create_agent(s['native_layout'],group,compile_flag=False)
        source=dict(s['model'])
        fresh=ag.model.state_dict()
        for k in fresh:
            if k.startswith(('cost_values.params.2.', 'target_cost_values.params.2.')):
                source[k]=fresh[k]
        ag.load(dict(model=source))
        ag.model.eval().requires_grad_(False)
        net=ag.model.cost_values
        net.params.requires_grad_(True)
        params=list(net.parameters())
        opt=torch.optim.Adam(params,lr=cfg.lr,capturable=True)
        torch.cuda.synchronize()
        t=perf_counter()
        with torch.no_grad():
            def latent(ix):
                z=[];a=[]
                for j in ix.split(2048):
                    inp,act=inputs(j)
                    z.append(ag.model.encode(inp,None))
                    a.append(act)
                return torch.cat(z),torch.cat(a)
            if family=='direct':
                z,a=latent(index)
                z0,a0=latent(torch.from_numpy(ids[initial]))
        net.train()
        for j in range(0,n,options['init_batch']):
            sl=slice(j,j+options['init_batch'])
            pred=ag.predictions(z[sl],a[sl],'cost_values')
            lp,lx=errors(pred,mc_targets(ag,g[sl]))
            loss=(lp+lx).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,cfg.grad_clip_norm)
            opt.step()
        torch.cuda.synchronize()
        seconds=perf_counter()-t
        net.eval()
        with torch.no_grad():
            def summarize(zz,aa,gg):
                parts=[safety_members(ag,b,c) for b,c in zip(zz.split(2048),aa.split(2048))]
                p,x,q=[torch.cat(b,dim=1).mean(0) for b in zip(*parts)]
                assert torch.isfinite(p+q).all()
                return dict(n=len(gg),true_p=float((gg>0).float().mean()),true_q=float(gg.mean()),
                            pred_p=float(p.mean()),pred_q=float(q.mean()),mean_x=float(x.mean()))
            cfgs[family]=dict(seconds=seconds,updates=options['init_updates'],seed=options['init_seed'],
                branches='AC' if family=='direct' else 'BD',fit_actions=summarize(z,a,g),
                fifo_initial=summarize(z0,a0,torch.from_numpy(g0).cuda()),
                recent_initial=summarize(z0[-len(window):],a0[-len(window):],torch.from_numpy(window).cuda()))
        assert len(opt.state)==len(params) and all(int(opt.state[p]['step'])==options['init_updates'] for p in params)
        base.atomic_torch_save(dict(summary=cfgs[family],model=net.state_dict(),adam=[opt.state[p] for p in params],
                                    history=window.tolist(),calibration=cal),out)
        print(family,cfgs[family],flush=True)
    base.atomic_write_json(ROOT/'reports/initialization.json',cfgs)
if __name__=='__main__': run()
