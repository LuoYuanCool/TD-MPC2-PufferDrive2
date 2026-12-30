"""Separate deterministic online evaluation process. No score-dependent training except confirmed double collapse."""
from sim25 import *
def online(k):
    obj=get(f'fast/online/{k}.pt')
    assert obj['run']==RUN and obj['k']==k and obj['sha']==digest(obj['model'])
    return obj['model']
dev={102000,105000,110000,120000,130000,140000}
diag={110000,120000,130000,140000}
more={115000,125000,135000}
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
def main():
    l=lock('eval')
    freeze('evidence/eval_lock.json',[HOME/'eval25.py',HOME/'sim25.py',HOME/'collect17.py',Path('rosters/split.csv')])
    scope();review={}
    for k in sorted(set(range(102000,140001,2000))|dev|more):
        while not Path(f'fast/online/{k}.pt').exists():
            if Path('evidence/stop.json').exists():return
            time.sleep(4)
        for pool in ['dev']+(['diagnostic'] if k in diag|more else []):
            a=evaluate(pool,k)
            if k in [110000,120000]:
                y=a['y'];review.setdefault(str(k),dict(confirmed=False))[pool]=[y[0],y[1]+y[2],y[3]]
        if k==120000:
            if stop({t:dict(r,confirmed=True) for t,r in review.items()}):
                for t in review:
                    for pool in ['dev','diagnostic']:ev(pool,ARM,int(t),online(int(t)),False,check=True)
                    review[t]['confirmed']=True
                assert stop(review);write('evidence/stop.json',review)
            write('evidence/review.json',dict(records=review,stop=stop(review)))
            if stop(review):return
    write('evidence/eval_end.json',dict(k=k,arm=ARM,clock=time.time()))
if __name__=='__main__':main()
