"""Matched, disjoint rounds of policy corrections. E reassigns 16/64 anchor draws to verified recovery intervals."""
from core09 import *
from train09 import CONFIG
import time
def advance(arm,stage):
    assert arm in ('D','E') and 0<=stage<3
    torch.use_deterministic_algorithms(True)
    folder=ROOT/arm;folder.mkdir(exist_ok=True)
    ids=load(ROOT/'data/identity.json');cfg=load(ROOT/'config.json')
    assert cfg==CONFIG and cfg['weight_ref']==32 and cfg['warm']==256 and cfg['updates']==1024
    cache=get(ROOT/'data/cache.pt')
    assert cache['parent_id']==ids['parent']==digest(PARENT)
    start=(stage+1)*256;stop=start+256
    shared=ROOT/'warm/actor.pt' if stage==0 else folder/f'round{stage}.pt'
    ck=get(shared)
    assert ck['step']==start and ck['config']==cfg
    parts=[get((ROOT/'D' if stage==0 else folder)/f'sample{stage}_{i}.pt') for i in range(2)]
    assert all(p['source']==digest(shared) for p in parts)
    cat=lambda name:torch.cat([p[name] for p in parts])
    rows=[r for p in parts for r in p['rows']]
    lost=[r for p in parts for r in p['lost']]
    assert len(set(r['map_id'] for r in rows))==len(rows)==250
    z,a=cat('demo'),cat('act')
    rz,ra=cat('priority'),cat('target')
    assert len(z)>0 and len(rz)>0 and torch.isfinite(z).all() and torch.isfinite(rz).all()
    zref,aref=cache['ref'],cache['ref_act']
    priority=16 if arm=='E' else 0
    info=dict(stage=stage,arm=arm,begin=start,end=stop,old_count=len(rows),queried=sum(r['tried'] for r in rows),
              current_failed=sum(r['before']!=0 for r in rows),selected=sum(r['selected']>0 for r in rows),
              frames=len(z),checked=256,anchor_failed=sum(p['nlost'] for p in parts),
              confirmed=len(lost),priority_frames=len(rz),priority_draws=priority,
              query_steps=sum(p['steps'] for p in parts),probe_steps=sum(p['probe_steps'] for p in parts))
    print(info)
    table(folder/f'train{stage}.csv',rows);table(folder/f'critical{stage}.csv',lost)
    dump(folder/f'stage{stage}.json',info)
    p=parent();teacher=head(p)
    w={k:v.clone().detach().requires_grad_(True) for k,v in ck['head'].items()}
    assert list(w)==list(teacher)
    opt=torch.optim.Adam(list(w.values()),lr=cfg['lr'])
    opt.load_state_dict(ck['optim'])
    assert not (folder/f'round{stage+1}.pt').exists()
    @torch.no_grad()
    def probe():
        err=lambda x,y:float((torch.cat([pi(b,w) for b in x.split(512)])-y).abs().mean())
        return dict(demo_mae=err(cache['demo'],cache['act']),anchor_mae=err(zref[::8],aref[::8]),
            pool_mae=err(z,a),shift=float(sum((w[k]-teacher[k]).square().sum() for k in w).sqrt()))
    starttime=time.monotonic()
    with (folder/'fit.jsonl').open('a') as f:
        def report(k,loss=None):
            row=dict(arm=arm,updates=k,elapsed=round(time.monotonic()-starttime,2),loss=loss,**probe())
            print(json.dumps(row),file=f,flush=True);print(row,flush=True)
        report(start)
        for s in range(start+1,stop+1):
            # Shared update-indexed anchor draws, independent of the correction pool.
            rng=np.random.default_rng(cfg['seed']*100000+s)
            j=torch.from_numpy(rng.integers(len(zref),size=cfg['n_ref']))
            i=torch.from_numpy(rng.integers(len(z),size=cfg['n_demo']))
            ax,ay=zref[j],aref[j]
            if priority:
                q=torch.from_numpy(rng.integers(len(rz),size=priority))
                ax[:priority]=rz[q];ay[:priority]=ra[q]
            x=torch.cat((z[i],ax))
            y=torch.cat((a[i],ay))
            raw=mu(x,w)
            L=F.binary_cross_entropy_with_logits(2*raw,(y+1)/2,reduction='none').mean(1)
            d,r=L.split((len(i),len(j)))
            loss=(d.mean()+cfg['weight_ref']*r.mean())/(1+cfg['weight_ref'])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norm=nn.utils.clip_grad_norm_(list(w.values()),cfg['clip_norm'],error_if_nonfinite=True)
            opt.step()
            if s%128==0 or s==stop:report(s,[float(d.mean()),float(r.mean()),float(norm)])
    assert sum(float((v-teacher[k]).abs().sum()) for k,v in w.items())>0
    for k in ['_pi.2.weight','_pi.2.bias']:assert torch.equal(w[k][2:],teacher[k][2:])
    trained={k:v.detach() for k,v in w.items()}
    out=dict(head=trained,optim=opt.state_dict(),parent_id=ids['parent'],arm=arm,step=stop,config=cfg,pool_rows=len(z))
    save(folder/f'round{stage+1}.pt',out)
    if stage==2:
        save(folder/'actor.pt',out)
        # Store only a deployment state_dict and provenance. Never resume RL with stale optimizer state.
        save(folder/'policy.pt',dict(model=dict(p,**trained),parent_id=ids['parent'],arm=arm,
             pilot09_updates=stop,variant='deterministic_actor',base='350K EMA'))
        state=get(folder/'policy.pt')['model']
        assert set(state)==set(p) and all((torch.equal(v,trained[k] if k in trained else p[k]) if torch.is_tensor(v) else v==p[k]) for k,v in state.items())

if __name__=='__main__':advance(sys.argv[1],int(sys.argv[2]))
