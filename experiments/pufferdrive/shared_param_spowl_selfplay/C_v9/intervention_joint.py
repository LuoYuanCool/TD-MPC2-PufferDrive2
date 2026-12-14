"""Frozen-encoder four-class diagnostic, trained only on online Replay from each final checkpoint."""
from time import perf_counter
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from interventions import ROOT, STORE, TABLES, SPEC, atomic_torch_save, read
from common_sp import atomic_write_json

PROBE = SPEC['probe']


def head(inp):
    return nn.Sequential(nn.Linear(inp, PROBE['hidden']), nn.Mish(), nn.Linear(PROBE['hidden'],4))


def joint(agent, probe, z, a):
    """(0,continue), (0,end), (1,continue), (1,end); apply known deterministic time exhaustion."""
    probs = probe(torch.cat((z,a),-1)).softmax(-1)
    q0,q1,q2,q3 = probs.split(1,-1)
    last = z[..., -1:] <= (1.5/90)
    return torch.cat((q0*(~last),q1+q0*last,q2*(~last),q3+q2*last),-1)


def validation(p, y):
    # Ten bins, no threshold fitting or event weighting.
    result = dict(frames=len(y), joint_nll=float(-np.log(p[np.arange(len(y)),y].clip(1e-30)).mean()))
    for name, idx in [('clean_continue',[0]),('clean_end',[1]),('incident_continue',[2]),
                      ('incident_end',[3]),('e',[2,3]),('u',[0]),('s',[0,2])]:
        score = p[:,idx].sum(1)
        truth = np.isin(y,idx).astype(float)
        ix = np.minimum((10*score).astype(int),9)
        cnt,obs,hyp = [np.bincount(ix,weights=v,minlength=10) for v in (None,truth,score)]
        result[name] = dict(n_events=int(truth.sum()), predicted=float(score.mean()),actual=float(truth.mean()),
                            brier=float(np.mean((score-truth)**2)),ece=float(abs(obs-hyp).sum()/len(y)),
                            bins=[dict(n=int(n),actual=float(o/n) if n else None,predicted=float(h/n) if n else None)
                                  for n,o,h in zip(cnt,obs,hyp)])
    return result


def transitions(replay):
    from cv9_replay import complete_parent
    idx = complete_parent(replay)[0]
    nxt = (idx+1)%replay['capacity']
    f = replay['fields']
    maps=f['map_id'].numpy()[idx]
    # Map partition depends only on training map identity, not vehicle, label or checkpoint.
    mask=np.zeros(10000,bool)
    mask[np.random.default_rng(PROBE['seed']).permutation(len(mask))[:int(len(mask)*PROBE['train_map_fraction'])]]=True
    tr=mask[maps]
    label = 2*(f['native_event'].numpy()[nxt]!=0)+(f['terminated'].numpy()[nxt].astype(bool)|f['time_limit'].numpy()[nxt])
    assert np.array_equal(f['episode'].numpy()[idx],f['episode'].numpy()[nxt])
    assert np.all((maps>=0)&(maps<len(mask)))
    assert set(maps[tr]).isdisjoint(maps[~tr])
    return idx,nxt,maps,tr,label


def fit(group,agent):
    start = perf_counter()
    path = STORE/f'{group}_joint_probe.pt'
    if not path.exists():
        ck = torch.load(ROOT/group/'checkpoints/resume.pt', map_location='cpu', weights_only=False, mmap=True)
        if ck['group']!=group or ck['gradient_updates']!=300000:
            raise ValueError('Only final 300K online Replay can train the joint probe')
        ix,nxt,maps,tr,y = transitions(ck['replay'])
        f = ck['replay']['fields']
        # These latents are computed once with no learner updates, no eval trajectories and no gradient path.
        chunks=[]
        with torch.no_grad():
            for begin in range(0,len(ix),2048):
                part=slice(begin,begin+2048)
                obs=torch.cat([f[k][ix[part]] for k in ('obs','condition','task_clock')],-1)
                z=agent.model.encode(obs.to(agent.device),None)
                chunks.append(torch.cat((z.cpu(),f['action'][nxt[part]]),-1))
        a=torch.cat(chunks)
        del chunks, ck, f
        if not torch.isfinite(a).all():
            raise FloatingPointError('Invalid first-life representation')
        torch.manual_seed(PROBE['seed'])
        net=head(a.shape[1]).to(agent.device)
        optimizer=torch.optim.Adam(net.parameters(),lr=PROBE['lr'])
        counts,losses = 0,[]
        rng=np.random.default_rng(PROBE['seed'])
        labels=torch.from_numpy(y.astype(np.int64))
        for _ in range(PROBE['epochs']):
            order=rng.permutation(np.flatnonzero(tr))
            total = 0.
            for b in range(0,len(order),PROBE['batch_size']):
                ids=order[b:b+PROBE['batch_size']]
                loss=F.cross_entropy(net(a[ids].to(agent.device)),labels[ids].to(agent.device))
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                total+=loss.detach()*len(ids)
                counts+=1
            losses.append(float(total/len(order)))
        net.eval().requires_grad_(False)
        fit_seconds=perf_counter()-start
        with torch.no_grad():
            val=np.flatnonzero(~tr)
            pred=[];raw=[]
            for b in range(0,len(val),4096):
                x=a[val[b:b+4096]].to(agent.device)
                raw.append(net(x).softmax(-1).cpu().numpy())
                pred.append(joint(agent,net,x[:,:-2],x[:,-2:]).cpu().numpy())
            pred=np.concatenate(pred)
            if not np.isfinite(pred).all():
                raise FloatingPointError('Invalid joint event probabilities')
        summary=dict(group=group,train_maps=np.unique(maps[tr]).tolist(),heldout_maps=np.unique(maps[~tr]).tolist(),
                     training_labels=np.bincount(y[tr],minlength=4).tolist(),train_frames=int(tr.sum()),
                     updates=counts,train_ce=losses,fit_seconds=fit_seconds,total_seconds=perf_counter()-start,
                     raw=validation(np.concatenate(raw),y[~tr]),used=validation(pred,y[~tr]))
        atomic_torch_save(dict(inp=a.shape[1],network=net.state_dict(),summary=summary),path)
    state=read(path)
    summary=state['summary']
    atomic_write_json(TABLES/f'{group}_probe.json',summary)
    print(group,'joint probe heldout:',summary['used']['frames'],'frames, event rate',summary['used']['e']['actual'],
          'pred',summary['used']['e']['predicted'],'ECE',summary['used']['e']['ece'],'fit s',summary['fit_seconds'])
    probe=head(state['inp'])
    probe.load_state_dict(state['network'])
    return probe.to(agent.device).eval().requires_grad_(False)
