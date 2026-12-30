"""Secondary training fold, fixed 6 proposals per family and root. Only simulator diagnostics."""
from probe_retries import s,axes,Change
from probe_actor import *
from collections import Counter
s.s.model11.env._private_bridge.__globals__['BUILD']=Path(os.environ['TMPDIR'])
def go():
    meta=js(Z.parent/'export_check.json')
    assert sha(J/'snap/130000.pt')==meta['checkpoint_sha256']
    actor,d=s.get_actor(130000)
    assert d==meta['state_sha256']
    sim=s.Simulator(actor)
    cohort=[int(r['map_id']) for r in csv.DictReader((Z/'mechanism.csv').open())]
    assert len(cohort)==len(set(cohort))==384 and set(cohort)<=s.pool
    assert set(cohort).isdisjoint(np.random.default_rng(291307).choice(sorted(s.pool),384,replace=False))
    base=sim.drive([s.job(m) for m in cohort])
    failed={r['m']:r for r in base if r['y']}
    print('factual',Counter(b['y'] for b in base),flush=True)
    cond={str(j):(k,1+d*[.10,.15,.10][k]) for j,(k,d) in enumerate(axes)}
    for name,(k,v) in cond.items():sim.actors[name]=Change(actor,k,v).eval()
    impulses=[(-.25,0),(.25,0),(-.50,0),(.50,0),(0,-.035),(0,.035)]
    for name,(k,v) in cond.items():
        for fct in [.8,1.2]:sim.actors[name+'@'+str(fct)]=Change(actor,k,1+fct*(v-1)).eval()
    def case(m,lag,f,i,fct=1.):
        t=max(0,5*((failed[m]['T']-lag)//5))
        if f=='P':return s.job(m,str(i) if fct==1. else str(i)+'@'+str(fct),interval=(t,90))
        w=np.clip((t+12-np.arange(90))/6,0,1)*(np.arange(90)>=t)
        return s.job(m,interval=(t,90),bias=(fct*w[:,None]*np.array(impulses[i])).astype('f'))
    results={}
    def run(keys):
        for j in range(0,len(keys),48):
            part=keys[j:j+48]
            js=[case(*k) for k in part]
            for k,b,r in zip(part,js,sim.drive(js)):
                t=b['interval'][0];z=failed[k[0]]
                assert np.array_equal(r['x'][:t+1],z['x'][:t+1]) and np.array_equal(r['a'][:t],z['a'][:t])
                results[k]=r['y']==0
    run([(m,l,f,i) for l in [30,50] for f in 'PA' for i in range(6) for m in failed])
    run([(m,l+t,f,i) for (m,l,f,i),v in list(results.items()) if v for t in (-5,5)])
    run([(m,l,f,i,q) for (m,l,f,i),v in list(results.items()) if l in [30,50] and v for q in (.8,1.2)])
    out=dict(actor=d,sha256=sha(Z/'mechanism.csv'),base=dict(Counter(b['y'] for b in base)),disturbances=impulses,episodes=sim.count,ego_steps=sim.frames,scope='mechanism fold, simulated SDC availability only')
    for l in [30,50]:
        rec={}
        for f in 'PA':
            wins={(m,i) for m in failed for i in range(6) if results[m,l,f,i]}
            ok={m for m,i in wins}
            robust={m for m,i in wins if all(results[m,l+t,f,i] for t in (-5,5))}
            scale={m for m,i in wins if all(results[m,l,f,i,q] for q in (.8,1.2))}
            both={m for m,i in wins if all(results[m,l,f,i,q] for q in (.8,1.2)) and all(results[m,l+t,f,i] for t in (-5,5))}
            true_shift={m for m in both if failed[m]['T']>=l}
            rec[f]=(ok,robust,scale,both,true_shift)
            out[f+str(l)]=dict(scale=len(scale),both=len(both),has_nonduplicate_shift=len(true_shift),repaired=len(ok),stable=len(robust),by_kind=dict(Counter(failed[m]['y'] for m in ok)),stable_by_kind=dict(Counter(failed[m]['y'] for m in robust)),winners=len(wins),unique_starts=len(set((m,max(0,5*((failed[m]['T']-l)//5))) for m in ok)))
        out['both'+str(l)]=dict(scale=len(rec['P'][2]|rec['A'][2]),both=len(rec['P'][3]|rec['A'][3]),has_nonduplicate_shift=len(rec['P'][4]|rec['A'][4]),union=len(rec['P'][0]|rec['A'][0]),stable_union=len(rec['P'][1]|rec['A'][1]),overlap=len(rec['P'][0]&rec['A'][0]),start_0=sum(r['T']<l+5 for r in failed.values()))
    out['same_30_50_root']=sum(r['T']<35 for r in failed.values())
    out['six_mixed_30']=sum(any(results[m,30,f,i] for f,i in [('P',1),('P',2),('P',5),('A',2),('A',4),('A',5)]) for m in failed)
    print(json.dumps(out))
    save('transfer_probe.json',out)
if __name__=='__main__':
    with torch.inference_mode():go()
