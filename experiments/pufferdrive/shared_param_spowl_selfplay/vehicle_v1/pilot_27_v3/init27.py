from engine27 import *
from cohorts17 import initial
def prepare():
 assert not (I/'ready.json').exists()
 assert sha(EMA)=='45db0af1e7602f53a85f77f7cb45d0aa6fa946fb3007160f932aed6df6e70344'
 assert sha(WM)=='b99e54f19d074b0e4ac09dee7021119b44ed09df3de9e895ddb343d9dbb01219'
 assert sha(H/'ref/v3/split27_v3.json')=='8b8bd0182a17d41140f4bf41145c753ffa3f7dad77acfb6789f0cb047f620a8b'
 for k,v in split['source_hashes'].items():
    if k!='parent27.jsonl':assert sha(V/k)==v
 c=rd(P/'contract.json');legal=set(c['train']);remaining=legal-set(split['excluded_probe'])
 assert len(legal)==5428 and len(remaining)==4907 and len(pool)==4523 and set(audit)==set(np.random.default_rng(271231).choice(sorted(remaining),384,replace=False))
 assert pool==remaining-set(audit) and mix==set(np.random.default_rng(271232).choice(learn,2262,replace=False)) and pool-mix==set(split['revisit_center'])
 assert len({r['scenario_id'] for r in roster.values()})==len(roster)
 for r in read(P/'rosters/split.csv'):
    assert key(roster[key(r)[0]])==key(r)
    if r['pool'] in ('dev','confirm','diagnostic'):assert key(r)[0] not in legal
 assert not legal.intersection(c['watch'])
 scenes={roster[m]['scenario_id'] for m in legal}
 for f in (P/'official').glob('*.csv'):
    assert sha(f)==c['official']['hashes'][f.stem] and not scenes.intersection(x['scenario_id'] for x in read(f))
 for m in sorted(legal):assert key(initial(M,m))==key(roster[m])
 table(I/'maps.csv',[dict(**identity(m),source='audit' if m in audit else 'excluded' if m not in pool else 'mix' if m in mix else 'center') for m in sorted(legal)])
 for group,z in [('dev',dev),('confirm',confirm),('replication',replication)]:table(I/(group+'_list.csv'),z)
 assert [key(x) for x in dev]==[key(x) for x in read(P/'rosters/split.csv') if x['pool']=='dev']
 q=get(EMA);w=get(WM);st=graph(q['model']);p=I/'parent.pt'
 assert q['variant']=='ema' and w['variant']=='raw' and w['gradient_updates']==q['gradient_updates']==350000 and w['readout_updates']==350000
 assert len(st)==39 and w['native_layout']==q['native_layout'] and all(torch.isfinite(v).all() for v in st.values())
 assert all((torch.equal(q['model'][k],v) if torch.is_tensor(v) else q['model'][k]==v) for k,v in w['model'].items() if k.startswith(('_dynamics','task_values')))
 assert all(torch.equal(q['readout']['params'][k],v) for k,v in w['readout']['params'].items())
 v=snap(p,st,0,'C0')
 avg=[V/f'pilot_20/D/pilot_01/common/checkpoints/step-{k:08d}.pt' for k in [80000,90000,100000]]
 models=[graph(get(f)['model']) for f in avg]
 ref={k:torch.stack([s[k] for s in models]).mean(0) if a.is_floating_point() else a for k,a in models[0].items()}
 old=P/'P26B/snap/ema.pt';assert sha(old)=='eb7621315727957521982308b82e6cefabda6e15e833b6018eeaad89c17d0074'
 assert st.keys()==ref.keys()==get(old)['model'].keys()
 snap(I/'ref20.pt',ref,0,'ref20');snap(I/'ref26.pt',get(old)['model'],0,'ref26')
 print('LOCKED',v)
 fleet=Fleet(8)
 try:
    precision=fleet.work.submit(block,(p,[],'baseline')).result()
    d=fleet.run(p,dev,'official');print('DEV',counter(score(d)))
    table(I/'dev.csv',d);assert score(d).count(0)==663
    start=time.time()
    census=fleet.clean(p,learn,'census')
    med=np.median(np.abs(np.concatenate([u.pop('mu') for u in census])),axis=0)
    dirs=np.array([[3,.0475],[6,-.095],[6,.095],[12,-.19]])*np.clip(med/[22.86,.0625],[.05,.25],1.)
    table(I/'census.csv',[dict(**identity(u.pop('m')),**u) for u in census])
    print('CENSUS',counter(score(census)),med,time.time()-start)
    write(I/'ready.json',dict(run=RUN,seed=1,eval_seed=20261119,precision=precision,model=v,scenarios=counter(score(census)),dev=counter(score(d)),median=med,directions=dirs,
         sigma=np.sqrt((dirs**2).mean(0))/2,inputs={str(f):sha(f) for f in [EMA,WM,*avg,old,*I.glob('*.csv'),*H.glob('*.py'),*I.glob('*.pt')]},layout=w['native_layout'],at=time.time()))
 finally:fleet.close()
if __name__=='__main__':
 with lock(I/'init.lock'):prepare()
