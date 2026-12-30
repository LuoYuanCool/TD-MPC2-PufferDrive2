"""Pilot09 stage I. Replay-only supervised policy fit. No environment modules or other optimizers."""
from core09 import *
import time
CONFIG=dict(seed=910,lr=0.00003,updates=1024,warm=256,n_demo=64,n_ref=64,weight_ref=32.0,
            clip_norm=1.0,query_cap=4,primary='last actor, no post-selection',base='350K EMA')
def fit(arm):
    assert arm in ['warm','B','C']
    torch.use_deterministic_algorithms(True)
    cfg=load(ROOT/'config.json')
    assert cfg==CONFIG
    folder=ROOT/arm
    folder.mkdir(exist_ok=True)
    ids=load(ROOT/'data/identity.json')
    assert digest(PARENT)==ids['parent'] and digest(ROOT/'data/cache.pt')==ids['cache']
    p=parent();cache=get(ROOT/'data/cache.pt')
    assert cache['parent_id']==ids['parent'] and cache['train_id']==ids['data']['train']
    assert not any(t.requires_grad for t in p.values() if torch.is_tensor(t))
    teacher=head(p)
    w={k:v.clone().detach().requires_grad_(True) for k,v in teacher.items()}
    opt=torch.optim.Adam(list(w.values()),lr=cfg['lr'])
    start=0;stop=cfg['warm'] if arm=='warm' else cfg['updates']
    zref,aref=cache['ref'],cache['ref_act']
    pool=cache if arm!='C' else get(ROOT/'data/selected.pt')
    z,a=pool['demo'],pool['act']
    assert torch.isfinite(z).all() and a.abs().max()<=1.00001 and len(z)==len(a)>0
    if arm!='warm':
        shared=ROOT/'warm/actor.pt';ck=get(shared)
        assert ck['config']==cfg and ck['parent_id']==ids['parent'] and ck['step']==cfg['warm']
        if arm=='C':assert pool['source']==digest(shared)
        for k in w:w[k].data.copy_(ck['head'][k])
        opt.load_state_dict(ck['optim']);start=ck['step']
    assert not (folder/'actor.pt').exists(), 'refuse to overwrite a completed arm'
    print('start',arm,'updates',start,stop,'pool',len(z),'anchors',len(zref))
    @torch.no_grad()
    def probe():
        err=lambda x,y:float((torch.cat([pi(b,w) for b in x.split(512)])-y).abs().mean())
        return dict(demo_mae=err(cache['demo'],cache['act']),anchor_mae=err(zref[::8],aref[::8]),
            pool_mae=err(z,a),shift=float(sum((w[k]-teacher[k]).square().sum() for k in w).sqrt()))
    starttime=time.monotonic()
    with (folder/'fit.jsonl').open('w') as f:
        def report(k,loss=None):
            row=dict(arm=arm,updates=k,elapsed=round(time.monotonic()-starttime,2),loss=loss,**probe())
            print(json.dumps(row),file=f,flush=True);print(row,flush=True)
        report(start)
        for s in range(start+1,stop+1):
            # Shared update-indexed anchor draws, independent of the correction pool.
            rng=np.random.default_rng(cfg['seed']*100000+s)
            j=torch.from_numpy(rng.integers(len(zref),size=cfg['n_ref']))
            i=torch.from_numpy(rng.integers(len(z),size=cfg['n_demo']))
            x=torch.cat((z[i],zref[j]))
            y=torch.cat((a[i],aref[j]))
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
    save(folder/'actor.pt',dict(head=trained,optim=opt.state_dict(),parent_id=ids['parent'],arm=arm,
                                step=stop,config=cfg,pool_rows=len(z)))
    if arm!='warm':
        # Store only a deployment state_dict and provenance. Never resume RL with stale optimizer state.
        save(folder/'policy.pt',dict(model=dict(p,**trained),parent_id=ids['parent'],arm=arm,
             pilot09_updates=stop,variant='deterministic_actor',base='350K EMA'))
        state=get(folder/'policy.pt')['model']
        assert set(state)==set(p) and all((torch.equal(v,trained[k] if k in trained else p[k]) if torch.is_tensor(v) else v==p[k]) for k,v in state.items())
    print('saved',arm,stop,digest(folder/'actor.pt'))
if __name__=='__main__':
    if sys.argv[1]=='init':
        path=ROOT/'config.json'
        if path.exists():assert load(path)==CONFIG
        else:dump(path,CONFIG)
    else:fit(sys.argv[1])
