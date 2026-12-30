from sim29 import *
def evaluate(k,split,version):
    name=f'{split}_{k}_{version}'
    path=J/f'eval/{name}.json';csvp=path.with_suffix('.csv')
    if path.exists():
        assert sha(csvp)==json.loads(path.read_text())['csv']
        return
    t=time.time()
    status('eval',k,name)
    a,d=get_actor('ema' if version=='ema' else k)
    if version=='mid':
        a=middle(a,get_actor(k-10000)[0]);d=digest(a)
    if split in ('dev','confirm','diagnostic'):
        rows=[s.roster[i] for i in splits[split]];folder=s.TROOT
        assert len(rows)==(768 if split=='dev' else 512)
    else:
        assert k==350000 and (J/'proof/final.json').is_file()
        f=HOME/f'official/{split}.csv';meta=json.loads((HOME/'official/lock.json').read_text())
        assert sha(f)==meta['hashes'][split]
        folder=directory(split);rows=list(csv.DictReader(f.open()));assert len(rows)==meta['sizes'][split]
    driver=Simulator(a)
    results=driver.drive([job(m) for m in rows],folder)
    tmp=path.with_suffix('.tmp')
    with tmp.open('w') as f:
        w=csv.writer(f);w.writerow(['map_id','scenario_id','track_id','y','steps','initial_distance','bearing_deg','v0'])
        for r in results:
            m=r['m'];geo=initial(Path(folder),int(m['map_id']))
            assert key(geo)==key(m)
            w.writerow([*key(m),r['y'],r['T'],geo['initial_distance'],geo['bearing_deg'],geo['v0']])
    os.replace(tmp,csvp)
    summary=dict(run=RUN,k=k,version=version,sha=d,split=split,n=len(rows),seed=s.EVAL_SEED,frames=driver.frames,
        counts=np.bincount([r['y'] for r in results],minlength=4).tolist(),csv=sha(csvp),seconds=time.time()-t)
    atom(path,summary,True)
    print('RESULT',summary,flush=True)
def watch():
    h=lock('eval')
    for k in [0,1000,5000]+list(range(10000,350001,10000)):
        while not ((J/f'snap/{k}.pt').exists() and (k!=350000 or (J/'proof/final.json').exists())):
            if (J/'STOP').exists():return
            status('eval',k,'await frozen actor')
            time.sleep(30)
        evaluate(k,'dev','raw')
        if 60000<=k<=140000:evaluate(k,'dev','mid')
    for v in ('raw','ema'):
        for split in ['replication','confirm','test','holdout','unseen','extra','diagnostic','dev']:
            evaluate(350000,split,v)
    status('eval',350000,'complete')
if __name__=='__main__':watch()
