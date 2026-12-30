"""F uses all prior critical intervals. G expands the same sampling to every 350K success. K projects only the correction gradient."""
from refresh09 import *
from time import monotonic
torch.use_deterministic_algorithms(True)
prior={s:ROOT.parent/('pilot_09_policy_keep' if s==909 else f'pilot_09_policy_s{s}') for s in (909,910,911)}
with np.load(TRAIN) as q:
    good=q['maps'][q['baseline']==0]
    failed=q['maps'][q['baseline']!=0]
cache=get(ROOT/'data/cache.pt')
pid=digest(PARENT)
assert cache['parent_id']==pid and cache['train_id']==load(P08/'data/identity.json')['train']

def encode_pairs(items):
    x=np.concatenate([v[1] for v in items])
    y=np.concatenate([v[2] for v in items])
    return emb(x),torch.from_numpy(y)

def schedule(seed):
    sch=load(prior[seed]/'data/rounds.json')
    others=np.setdiff1d(good,sch['probe'])
    rest=np.array_split(np.random.default_rng(seed+1000).permutation(others),3)
    keep=[sch['probe'][256*i:256*i+256]+v.tolist() for i,v in enumerate(rest)]
    assert len(set(sum(keep,[])))==len(good) and set(sum(keep,[]))<=trainids
    return sch,keep

def collect(w,sch,keep,arm,j):
    start=monotonic()
    plans=sch['repair'][250*j:250*(j+1)]
    probes=keep[j][:256] if arm=='F' else keep[j]
    assert set(plans+probes)<=trainids
    demos,rows,qsteps=repair(w,plans,sch['acts'])
    print('repair',arm,j,len(demos),'of',len(plans),round(monotonic()-start,1),flush=True)
    items,lost,steps,bad=critical(w,probes)
    z,a=encode_pairs(demos)
    r,t=encode_pairs(items)
    return dict(demo=z,act=a,priority=r,target=t,rows=rows,lost=lost,probe_steps=steps,
                steps=qsteps,nlost=bad,checked=len(probes))

def old_samples(seed,j):
    prev=prior[seed]
    cp=prev/('warm/actor.pt' if j==0 else f'E/round{j}.pt')
    parts=[get(prev/('D' if j==0 else 'E')/f'sample{j}_{k}.pt') for k in range(2)]
    assert all(t['source']==digest(cp) for t in parts)
    return dict(**{k:torch.cat([p[k] for p in parts]) for k in ['demo','act','priority','target']},
                **{k:sum([p[k] for p in parts],[]) for k in ['rows','lost']},
                **{k:sum(p[k] for p in parts) for k in ['steps','probe_steps','nlost']},checked=256)

def project(demo,keep):
    dot=torch.dot(demo,keep)
    if dot<0:
        # A strictly negative dot product implies a nonzero reference norm.
        return demo-(dot/torch.dot(keep,keep))*keep,1
    return demo,0

def update(ck,seed,z,a,r,t,steps=256,protect=False):
    w={k:v.clone().requires_grad_(True) for k,v in ck['head'].items()}
    opt=torch.optim.Adam(w.values(),lr=3e-5)
    opt.load_state_dict(ck['optim'])
    start=ck['step']
    conflicts=0
    for s in range(start+1,start+steps+1):
        rng=np.random.default_rng(seed*100000+s)
        j=torch.from_numpy(rng.integers(len(cache['ref']),size=64))
        i=torch.from_numpy(rng.integers(len(z),size=64))
        ax,ay=cache['ref'][j],cache['ref_act'][j]
        q=torch.from_numpy(rng.integers(len(r),size=16))
        ax[:16]=r[q];ay[:16]=t[q]
        raw=mu(torch.cat([z[i],ax]),w)
        y=torch.cat([a[i],ay])
        loss=F.binary_cross_entropy_with_logits(2*raw,(y+1)/2,reduction='none').mean(1)
        d,b=loss.split(64)
        obj=(d.mean()+32*b.mean())/33
        opt.zero_grad(set_to_none=True)
        if protect:
            params=list(w.values())
            gd=nn.utils.parameters_to_vector(torch.autograd.grad(d.mean(),params,retain_graph=True))
            gr=nn.utils.parameters_to_vector(torch.autograd.grad(b.mean(),params))
            adj,remove=project(gd,gr)
            conflicts+=remove
            joined=(adj+32*gr)/33
            for v,g in zip(params,joined.split([p.numel() for p in params])):
                v.grad=g.view_as(v)
        else:
            obj.backward()
        nn.utils.clip_grad_norm_(list(w.values()),1.,error_if_nonfinite=True)
        opt.step()
    return dict(head={k:v.detach() for k,v in w.items()},optim=opt.state_dict(),step=s,parent_id=pid,seed=seed,conflicts=conflicts)

def finish(name,ck):
    folder=ROOT/name
    assert ck['parent_id']==pid and set(ck['head'])==set(head(m))
    for k in ('_pi.2.weight','_pi.2.bias'):
        assert torch.equal(ck['head'][k][2:],m[k][2:])
    cp=folder/'actor.pt'
    save(cp,ck)
    save(folder/'policy.pt',dict(model=dict(m,**ck['head']),parent_id=pid,arm=name,
         pilot10_updates=ck['step'],variant='deterministic_actor',base='350K EMA'))
    stored=get(folder/'policy.pt')['model']
    assert set(stored)==set(m)
    for k,v in m.items():
        if k in ck['head']:v=ck['head'][k]
        assert torch.equal(stored[k],v) if torch.is_tensor(v) else stored[k]==v
    for split in ['dev','test']:evaluate(name,split,cp)
    dump(folder/'done.json',dict(arm=name,updates=ck['step'],actor=digest(cp),policy=digest(folder/'policy.pt')))

def run(arm,seed):
    name=arm+str(seed)
    folder=ROOT/name;folder.mkdir(exist_ok=True)
    if (folder/'done.json').exists():return
    sch,keep=schedule(seed)
    ck=get(prior[seed]/'warm/actor.pt')
    assert ck['parent_id']==pid and ck['step']==256 and ck['config']['seed']==seed and ck['config']['weight_ref']==32.
    pool=[]
    for stage in range(3):
        cp=folder/f'round{stage+1}.pt'
        sample=folder/f'data{stage}.pt'
        if sample.exists():
            u=get(sample)
        else:
            if arm=='K' and stage==0:
                u=get(ROOT/f'G{seed}/data0.pt')
            elif arm=='F' and stage<2:
                u=old_samples(seed,stage)
            else:
                u=collect(ck['head'],sch,keep,arm,stage)
            save(sample,u)
        pool.append(u)
        rz,ra=[torch.cat([v[k] for v in pool]) for k in ('priority','target')]
        if cp.exists():ck=get(cp)
        else:
            ck=update(ck,seed,u['demo'],u['act'],rz,ra,protect=arm=='K')
            if arm=='F' and stage==0:
                expected=get(prior[seed]/'E/round1.pt')['head']
                assert all(torch.equal(ck['head'][k],v) for k,v in expected.items())
                print('Pilot09 E first round identical',seed)
            save(cp,ck)
        info=dict(arm=name,stage=stage+1,step=ck['step'],checked=u['checked'],lost=u['nlost'],confirmed=len(u['lost']),
                  repairs=sum(v['selected']>0 for v in u['rows']),demo=len(u['act']),priority=len(u['target']),
                  pooled=len(ra),projections=ck['conflicts'] if arm=='K' else 0,cost=u['probe_steps']+u['steps'])
        dump(folder/f'stage{stage+1}.json',info); print(info)
    assert ck['step']==1024
    finish(name,ck)

if __name__=='__main__':
    arm=sys.argv[1]; assert arm in ('F','G','K')
    run(arm,int(sys.argv[2]))
