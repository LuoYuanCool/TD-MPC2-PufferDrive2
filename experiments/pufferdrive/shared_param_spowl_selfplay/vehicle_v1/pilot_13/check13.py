"""Pilot13-C verification on a real batch. No independent training group."""
import json
import torch
from model13 import ROOT, HEADS, cv12_model, model11
from learner13 import masked_mean, condition
from learner12 import Learner12
from C_v11.readout import OnlineReadout


def compare_paths(learner, batch, initial, reference=None):
    ag = learner.agent
    obs, a, _, pk = batch[:4]
    lam = learner.pid.readings['lambda_eff']
    ag.model.train()
    with torch.no_grad():
        z = ag.model.encode(obs, None)
    def run(stop):
        with torch.random.fork_rng(devices=[ag.device]):
            torch.cuda.set_rng_state(learner.imagination_rng,ag.device)
            (reward,risk),_,values,local,_ = learner.objectives(
                z, pk, update_scale=False, stop_direct=stop)
        valid = local[0]
        drive, task, _ = values
        def term(v):
            return -(masked_mean(ag.scale(v),valid,(1,2))*learner._rho_pi).mean()
        losses = dict(actor=(reward+lam*risk)/(1+lam), arrival=term(task*pk[:1,:,6:7]),
                      risk=risk, process=term(drive), reward=reward)
        return values, {k:cv12_model.vec(v,learner.pi_params) for k,v in losses.items()}

    vals, direct = run(False)
    stop_vals, base = run(True)
    assert all(torch.equal(x,y) for x,y in zip(vals,stop_vals))
    rows = {}
    for k,g in direct.items():
        b = base[k]
        h = g-b
        assert torch.isfinite(g).all() and b.norm()>0
        if initial or k=='process':
            assert torch.equal(g,b)
        else:
            assert h.norm()>0
        rows[k] = dict(full=float(g.norm()),recursive=float(b.norm()),explicit=float(h.norm()),
                       cosine=float((h@b)/(h.norm()*b.norm())) if h.norm() else None)
    if initial:
        with torch.no_grad(), torch.random.fork_rng(devices=[ag.device]):
            reference.agent.model.train()
            torch.cuda.set_rng_state(learner.imagination_rng,ag.device)
            orig = reference.objectives(z,pk,update_scale=False)[2]
            torch.testing.assert_close(vals,orig,rtol=1e-5,atol=2e-6)
            print('initial H3 max errors', [float((x-y).abs().max()) for x,y in zip(vals,orig)])
    for head in HEADS[:2] if ag.optim.state else ():
        w = getattr(ag.model, head).params['0','weight']
        m = ag.optim.state[w]['exp_avg']
        for v in (w,m):
            assert torch.isfinite(v).all()
            assert ((v[...,546:].norm()==0).item()) == initial
            assert ((v[..., -6:].norm()==0).item()) == initial
        print(head, 'action weight / Adam first moment norm',float(w[...,-6:].norm()),float(m[...,-6:].norm()))
    print('paths',int(ag.model.actor_update_count),json.dumps(rows,allow_nan=False))
    ag.model.eval()
    return rows


def inspect_batch(ag,learner,rep,batch,td,source):
    obs, a, _, pk = batch[:4]
    assert obs.shape==(4,256,1126) and pk.shape==(3,256,1141)
    f=rep._buffer._storage._storage
    j=td['row13'][:-1]
    valid=(j>=3)&td['clean'][:-1]&(f['episode'][j-3]==td['episode'][:-1])
    hist=pk[...,9:]
    assert torch.equal(hist[~valid],torch.zeros_like(hist[~valid]))
    b=j[valid]
    assert torch.equal(a,td['action'][1:].to(ag.device))
    for k in range(3):
        assert torch.equal(f['episode'][b-k-1],f['episode'][b])
        assert not f['native_event'][b-k].any()
        assert not f['time_limit'][b-k-1].any()
        assert torch.equal(hist[valid][:,1126+2*k:1128+2*k], f['action'][b-2+k].to(ag.device))
    assert torch.equal(hist[valid][:,:1121], f['obs'][b-3].to(ag.device))
    assert torch.isfinite(hist).all() and valid.any() and (~valid).any()
    print('TD valid prefixes',int(valid.sum()),'/',valid.numel())
    ref=torch.load(ROOT.parent/'pilot_11/runs/s1/A/checkpoints/step-00200000.pt',map_location='cpu',mmap=True,weights_only=False)
    par=torch.load(source,map_location='cpu',mmap=True,weights_only=False)
    def identical(x, y):
        if isinstance(x, dict):
            assert x.keys()==y.keys()
            for key in x:
                identical(x[key],y[key])
        elif isinstance(x,torch.Tensor):
            assert torch.equal(x,y)
        else:
            assert x==y, (x,y)
    for k in ('model','scale','learner','pid_readings'):
        identical(ref[k],par[k])
    for k in ('params','optimizer','updates'):
        identical(ref['readout'][k],par['readout'][k])
    print('Pilot11-A and parent identical: model, scale, learner, PID, readout incl Adam')
    assert len(par['replay']['fields']['episode'])==958110
    with torch.random.fork_rng(devices=[ag.device]):
        old,_,_=model11.create_agent(ref['native_layout'],ref['spec'],False)
        old.load(ref)
        old.scale.load_state_dict(ref['scale'])
        prev=Learner12(old,ref['calibration'],dict(ref['spec'],group='D'),OnlineReadout(ref['readout'],ag.device))
        prev.load_state_dict(ref['learner'])
        compare_paths(learner,batch,initial=True,reference=prev)
    print('initial checks passed')


if __name__ == '__main__':
    # Frozen checkpoints on common states. No optimizer steps or training draws.
    from model13 import load_model
    from learner13 import Learner13
    from summary11 import write
    from tensordict import TensorDict
    rep = torch.load(ROOT.parent/'pilot_01/D/checkpoints/resume-00200000.pt',
                     weights_only=False, map_location='cpu', mmap=True)['replay']
    f = rep['fields']
    starts = torch.tensor([i+(n-4)//2 for i,n in rep['spans'] if n>=4])
    sample = starts[torch.randperm(len(starts),generator=torch.Generator().manual_seed(20261119))[:1024]]
    ix = torch.arange(4)[:,None] + sample
    data = TensorDict({k: v[ix] for k,v in f.items()}, batch_size=ix.shape)
    assert torch.equal(data['episode'], data['episode'][:1].expand_as(data['episode']))
    rows = []
    for step in json.loads((ROOT/'experiment.json').read_text())['milestones']:
        path=ROOT/f'runs/s1/C/checkpoints/step-{step:08d}.pt'
        if not path.is_file():
            break
        ag,s=load_model(path)
        learner=Learner13(ag,s['calibration'],s['spec'],OnlineReadout(s['readout'],ag.device))
        learner.load_state_dict(s['learner'])
        replay=cv12_model.Replay(ag.cfg,200000,90,'fixed_length',device='cpu')
        for k,td in enumerate(data.split(256,dim=1)):
            learner.imagination_rng=torch.Generator(device=ag.device).manual_seed(13000+k).get_state()
            batch=[v.to(ag.device) if v is not None else None for v in replay._prepare_batch(td)]
            result=compare_paths(learner,batch,False)
            for name,r in result.items():
                rows.append(dict(step=step,batch=k,name=name,**r))
        del learner,ag,s
    write(ROOT/'runs/s1/paths.csv',rows)

