from diag20 import *
from worker import torchload,drive,sample
from cohorts17 import write
from pathlib import Path

@torch.inference_mode()
def score(arm,k,cohort,source):
    path=ROOT/'diag'/arm/f'{k}_{cohort}_{source}.csv'
    if path.exists():return
    pairs=torchload(ROOT/'heldout'/cohort/f'{source}.pt')['pairs']
    ck=get(find(arm,k))
    env=sim.environment([sim.roster[pairs[0]['m']]],sim.TROOT)
    try:w=sim.install(ck['model'],env.envs[0])
    finally:env.close()
    sc=Scorer(ck,w)
    xs=torch.tensor(np.stack([p['x'][-1] for p in pairs]))
    z0=sim.encode(xs);zalt=z0.clone()
    ok=[i for i,p in enumerate(pairs) if p['t']>=3]
    if ok:
        z=sim.encode(torch.tensor(np.stack([pairs[i]['x'][0] for i in ok])))
        aa=torch.tensor(np.stack([pairs[i]['prefix'][-3:] for i in ok]))
        for j in range(3):z=sc.next(torch.cat([z,aa[:,j]],-1))
        zalt[ok]=z
    n=len(pairs)
    a=torch.tensor(np.stack([p[q] for p in pairs for q in ('good','bad')]))
    z=z0.repeat_interleave(2,0)
    mu=sim.pi(z,w)
    info=dict(dist=(mu-a).norm(dim=-1))
    for code,zz in [('real',z),('record',zalt.repeat_interleave(2,0))]:
        v,p,_=task_scores(sc,zz,a)
        info[code+'_V']=v;info[code+'_P']=p
    amp=torch.tensor([[ddr['goal_weight']*np.clip((float(sim.roster[i['m']]['initial_distance'])-2)/ddr['goal_ramp_m'],0,1)] for i in pairs],dtype=torch.float32).repeat_interleave(2,0)
    gate=torch.ones_like(amp);pg=gate*0;steps=[]
    for j in range(3):
        rew,event=sc.read(z,a)
        z=sc.next(torch.cat([z,a],-1))
        alive=z[:,-1:]>0
        pg+=gate*event[:,1:2]
        gate*=event[:,:1]*alive
        steps.append((rew,event,alive))
        a=sim.pi(z,w)
    v=torch.cat([z,a],1)
    q=tdmath.two_hot_inv(torch.stack([m(v) for m in sc.q]),cfg).mean(0)
    risk=torch.stack([m(v)[:,:1].sigmoid() for m in sc.risks]).mean(0)
    sg,ps,_=task_scores(sc,z,a)
    dr,gg,rr=integrate(steps,torch.ones_like(gate,dtype=torch.bool),torch.ones_like(gate),lambda:(q,sg,risk))
    info.update(free_V=gg,free_P=pg+gate*ps,drive=dr,risk=rr,J=dr+amp*gg-sc.scale*sc.lam*rr/sim.model11.B_P)
    values={x:y.view(n,2).tolist() for x,y in info.items()}
    auto=drive([sample(p['m']) for p in pairs])
    less=drive([sample(p['m'],0,p['t'],'prefix',p['prefix']) for p in pairs])
    # The common prefix is always completely forced on the conditional decision test.
    rows=[]
    for i,p in enumerate(pairs):
        t=p['t'];assert less[i]['T']>t and np.array_equal(less[i]['x'][t],p['x'][-1])
        if arm=='H' and k==source:
            assert less[i]['hash']==p['ends'][0] and auto[i]['y']==p['auto']
        data=dict(mid=p['m'],scenario=p['scenario'],track=p['track'],t=t,j=p['j'],source=p['source'],sid=p['id'],side=p['side'],
            autonomous=auto[i]['y'],prefix=less[i]['y'],history=int(t>=3),label=p['R1'],y=p['y'],G=.99**p['R1'])
        for name,x in values.items():
            if name.startswith('record') and t<3:continue
            data[name+'_good'],data[name+'_bad']=x[i]
        rows.append(data)
    for r in rows:
        for f in values:
            for side in ['_good','_bad']:r.setdefault(f+side,'')
    write(path,rows)
    print('SINGLE',arm,k,cohort,source,len(pairs))

if __name__=='__main__':
    import eval_cache
    eval_cache.use(sim)
    sim.enforce_strict_fp32(sim.EVAL_SEED,label='score20')
    sim.device='cpu';torch.set_num_threads(1)
    arm=sys.argv[1]
    for t in sys.argv[2:]:
        k=int(t)
        (ROOT/'diag'/arm).mkdir(exist_ok=True,parents=True)
        run(arm,k,'B1',10000,'fixed')
        if k<=50000:
            for which in ('diagnostic','confirm'):score(arm,k,which,50000)
        else:score(arm,k,'diagnostic',350000)
