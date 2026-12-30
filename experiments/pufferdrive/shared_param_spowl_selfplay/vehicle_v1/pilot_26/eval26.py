from sim26 import *
spec=rd(HOME/'contract.json')
dev=set(spec['dev']);diag=set(spec['diagnostic'])
def evaluate(pool,k):
    begin=time.monotonic();extra=k not in (dev if pool=='dev' else diag)
    folder=Path('extra' if extra else 'counts')/pool/ARM
    folder.mkdir(exist_ok=True,parents=True)
    csvfile=folder/f'{k}.csv';meta=folder/f'{k}.json';st=online(k);v=digest(st)
    if meta.exists():
        r=rd(meta);assert r['version']==v and r['hash']==sha(csvfile)
        return r
    w=init(st);ids=rd('split.json')[pool]
    assert len(ids)==(768 if pool=='dev' else 512)
    records=[];motion=[]
    for off in range(0,len(ids),48):
        subset=ids[off:off+48]
        q=s.rollout([ident(m) for m in subset],s.TROOT,w,record=True)
        for j,m in enumerate(subset):
            n=int(q['end'][j]);y=int(q['y'][j]);a=q['a'][j,:n];speed=q['motion'][j,:n,2]
            assert np.allclose(q['x'][j,:n,2]*100,speed,atol=1e-5)
            u=dict(arm=ARM,k=k,mode='raw',**ident(m),y=y,steps=n)
            records.append(u)
            d=dict(**u,mean_v=float(speed.mean()),reverse=int((speed<-.5).sum()),slow=int((abs(speed)<.5).sum()),trace=hasher(a))
            for c,axis in enumerate(['long','steer']):
                b=a[:,c]
                d.update({axis+'_'+key:float(val) for key,val in dict(sat=(abs(b)>=.999).sum(),flip=(b[1:]*b[:-1]<-.81).sum(),amp=abs(b).mean(),first=b[0]).items()})
            motion.append(d)
    assert not csvfile.exists() or rows(csvfile)==[{a:str(v) for a,v in r.items()} for r in records]
    s.table(csvfile,records);s.table(f'tables/{pool}_{k}.motion.csv',motion)
    r=dict(k=k,arm=ARM,mode='raw',pool=pool,run=RUN,version=v,roster=sha('rosters/split.csv'),script=sha(__file__),bridge=sha(HOME/'collect17.py'),protocol='WOMD Global deterministic default FP32 seed 20261119 first terminal 90',hash=sha(csvfile),y=np.bincount([u['y'] for u in records],minlength=4).tolist(),steps=sum(u['steps'] for u in records),seconds=time.monotonic()-begin)
    write(meta,r);print(pool,k,r['y'],time.ctime(),flush=True);return r

if __name__=='__main__':
 l=lock('eval');scope()
 assert all(sha(HOME/f'official/{k}.csv')==h for k,h in spec['official']['hashes'].items())
 write(root/'proof/eval.json',dict(contract=sha(HOME/'contract.json'),source=modules(),order=spec['eval_order']))
 for k in sorted(dev|set(spec['extra'])):
    while not (root/f'snap/{k}.pt').exists() or k==350000 and not (root/'proof/final.json').exists():
        if (root/'STOP').exists():sys.exit(0)
        time.sleep(6)
    evaluate('dev',k)
    if k in diag:evaluate('diagnostic',k)
    if k==350000:evaluate('confirm',k)
 write(root/'proof/eval_done.json',dict(at=time.time(),k=k))
