"""Locked endpoints, no performance gates. No feedback to either learner."""
from engine27 import *
from shutil import copyfile
out=J/'final'
def run():
 while not all((J/k/'128/done.json').exists() for k in 'AB'):
    if (J/'STOP').exists():return
    time.sleep(20)
 init=rd(I/'ready.json')
 assert sha(EMA)==init['inputs'][str(EMA)]
 lockdata={'run':RUN,'config':sha(H/'config.json'),'split':sha(H/'ref/v3/split27_v3.json'),'protocol':'20261119/WOMD/FP32/Global',
     'files':{},'models':{},'order':['C0','A','B']}
 for k in 'AB':
    f=J/k;v=init['model']
    for r in range(1,129):
        d=f/f'{r:03d}';a=rd(d/'done.json')
        assert (a['run'],a['arm'],a['parent'],a['r'])==(RUN,k,v,r)
        for name in ['actor.pt','round.json','decision.json']:assert sha(d/name)==a['hashes'][name]
        assert (d/'shadow.json').exists()==(r%16==0)
        assert (d/'dev.csv').exists()==(r%32==0)
        v=a['version']
    assert (f/'round_one.json').is_file()
    assert digest(get(d/'actor.pt')['model'])==v
    lockdata['files'][k]=sha(d/'actor.pt');lockdata['models'][k]=v
 root=V/'pilot_19_p2/eval/replication/womd'
 rep=sha(P/'official/replication.csv')
 assert rep=='c5ea0bd2fd0e3f542f9a484e2560e20730057ad7be78e799e54f6100e46457ed'
 for tag,expected in [('M_ema',2680),('H_A',2720)]:
    info=rd(root/(tag+'.json'));f=root/(tag+'.csv')
    assert info['manifest']==rep and info['output']==sha(f) and info['counts'][0]==expected
    if tag=='M_ema':assert info['checkpoint']==info['encoder']==sha(EMA)
    assert list(map(key,read(f)))==list(map(key,replication))
    lockdata[tag]=info
 lockdata['confirm']=sha(I/'confirm_list.csv')
 if (out/'lock.json').exists():assert rd(out/'lock.json')==lockdata
 else:write(out/'lock.json',lockdata)
 print('LOCK',lockdata['models'])
 for k in ('H_A','M_ema'):
    for e in ('.csv','.json'):copyfile(root/(k+e),out/(k+e))
 fleet=Fleet(6)
 try:
    for name,group,mode in [('confirm',confirm,'official'),('replication',replication,'replication')]:
        for k in ('C0','A','B'):
            if (J/'STOP').exists():return
            if k=='C0' and name=='replication':continue # existing exact hash and order already verified
            p=I/'parent.pt' if k=='C0' else J/k/'128/actor.pt'
            path=out/f'{k}_{name}.csv';stamp=path.with_suffix('.json')
            if not stamp.is_file():
                start=time.time();rows=fleet.run(p,group,mode)
                assert list(map(key,rows))==list(map(key,group))
                table(path,rows)
                write(stamp,dict(name=name,arm=k,source=str(p),weights=sha(p),counts=counter(score(rows)),sha=sha(path),seconds=time.time()-start))
            a=rd(stamp);assert a['sha']==sha(path) and a['weights']==sha(p)
            print(name,k,a['counts'],time.ctime())
 finally:fleet.close()
 write(out/'terminal.done',dict(at=time.time(),date=time.ctime(),lock=sha(out/'lock.json')))
if __name__=='__main__':
 with lock(out/'terminal.lock'):run()
