"""One disposable T1 load. No parameter updates, collection or PID changes."""
import io
from contextlib import ExitStack
from statistics import median
from time import perf_counter
import torch
from runtime03 import ROOT, Runtime, START, CAL, calibration, parent_identity, spec_for, GROUPS, LOGS, base, check_equal
from objective03 import objectives


def vector(y, params):
    return torch.cat([g.flatten() for g in torch.autograd.grad(y,params,retain_graph=True)])


def main():
    if CAL.exists():
        print('Reusing calibrated alpha',calibration()['alpha'])
        return
    start=perf_counter()
    with ExitStack() as stack:
        state=Runtime(stack,'R0',ROOT/'build/calibration',{k:io.StringIO() for k in LOGS},calibration_only=True)
        ag,lr=state.ag,state.learner
        lam=state.pid.readings['lambda_eff']
        budget=state.pid.budget(START+1)
        scale=ag.scale.value.detach().clone()
        lr.alpha03=0.
        params=list(lr.pi_params)
        actor_ids={id(p) for p in params}
        others=[p for p in ag.model.parameters() if p.requires_grad and id(p) not in actor_ids]
        assert others and not any(p.requires_grad for p in lr.online.read.parameters())
        data=state.rep.sample_updates(16,world_step=state.vstep*16)
        batches=base.UpdateBatches(data,state.rep)
        records=[]
        noise=lr.imagination_rng.clone()
        for i in range(16):
            obs,_,_,packed,task=batches.sample()
            ag.model.eval()
            with torch.no_grad():
                z=ag.model.encode(obs,None)
            ag.model.train()
            ag.model.target_task_values.eval()
            ag.model.target_cost_values.eval()
            def joint(pair):
                r,c=pair
                return (r+lam*(c-budget))/(1+lam)
            def forward(auxiliary):
                with torch.random.fork_rng(devices=[ag.device]):
                    torch.cuda.set_rng_state(noise,ag.device)
                    ag.scale.value.copy_(scale)
                    query=objectives.__get__(lr) if auxiliary else lr.objectives
                    result=query(z,packed,both=(i==15))
                    return result,torch.cuda.get_rng_state(ag.device),ag.scale.value.clone()
            old,stream,sc=forward(False)
            orig=joint(old[0])
            g0=vector(orig,params)
            probe=[]
            lr.aux_probe=lambda *x: probe.append(x)
            new,following,sn=forward(True)
            loss=joint(new[0])
            gnew=vector(loss,params)
            assert len(probe)==1
            aux,mask,a=probe[0]
            assert torch.equal(a,old[3][1]) and torch.equal(following,stream) and torch.equal(sc,sn)
            assert torch.equal(orig,loss) and all(torch.equal(a,b) for a,b in zip(old[0],new[0]))
            if i==15:
                for key in (True,False):
                    assert all(torch.equal(a,b) for a,b in zip(old[1][key],new[1][key]))
            da=torch.autograd.grad(aux,a,retain_graph=True)[0]
            assert not da[~mask.expand_as(da)].count_nonzero()
            g1=vector(aux/(1+lam),params)
            no_extra=torch.autograd.grad(aux,others,allow_unused=True)
            assert all(g is None for g in no_extra)
            assert all(torch.isfinite(t).all() for t in (orig,loss,aux,da,g0,g1,gnew))
            torch.testing.assert_close(g0,gnew,rtol=1e-5,atol=1e-7)
            x,y=float(g0.norm()),float(g1.norm())
            count=int(mask.sum())
            if count and y>0:
                assert float(da.norm())>0
            records.append(dict(batch=i,active=count,loss=float(orig.detach()),aux=float(aux.detach()),
                action_max_difference=float((a-old[3][1]).detach().abs().max()),
                loss_max_difference=float(abs(loss-orig).detach()),grad_max_difference=float((g0-gnew).abs().max()),
                non_actor_connected=0, action_gradient_norm=float(da.norm()),g0=x,g1=y,ratio=x/y if count and y>0 else None))
            noise=following
            del old,new,orig,loss,da,probe,a,aux
        ag.scale.value.copy_(scale)
        assert state.pid.total['n']==state.updates==int(ag.model.actor_update_count)==state.online.updates==START
        ratios=[r['ratio'] for r in records if r['ratio'] is not None]
        assert ratios and median(ratios)>0
        alpha=0.10*median(ratios)
        record={'pass':True,'parent':parent_identity(),'valid_batches':len(ratios),'batches':records,
                'alpha':alpha,'formula':'0.10 * median(norm(g0)/norm(g1))','lambda_eff':lam,'d_k':budget,
                'scale':float(scale),'lr':{k:v['lr'] for k,v in state.imported['after'].items()},
                'seconds':perf_counter()-start,'formal_updates':0,'device':torch.cuda.get_device_name(),
                'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20}
        base.atomic_write_json(ROOT/'reports/parent_restore.json',state.imported)
        base.atomic_write_json(CAL,record)
        print('PASS',len(ratios),'batches', 'alpha',alpha,'lr',record['lr'],'PID',lam, 'peak MiB',record['peak_allocated_mib'],flush=True)


if __name__=='__main__':
    main()
