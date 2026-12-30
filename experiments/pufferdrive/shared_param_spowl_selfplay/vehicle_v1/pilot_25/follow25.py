"""Read-only held-out observations on training maps. All due F(0), unique within each version."""
from sim25 import *
from eval25 import online
def main():
    lk=lock('follow')
    freeze('evidence/follow_lock.json',[HOME/'follow25.py',HOME/'sim25.py',HOME/'eval25.py',Path('rosters/legal.json')])
    d=Path('tables/follow');d.mkdir(exist_ok=True)
    legal=set(scope()['train']);due=defaultdict(lambda:defaultdict(list))
    new=set();seen=set();aid=set();after=set()
    def enroll(m,k,tag):
        for delta in (1000,5000,10000):due[k+delta][m].append([tag,k])
    for k in range(100000,140001,1000):
        while (k<140000 and not Path(f'fast/pairs/{k}.done.json').exists()) or rd('evidence/latest.json')['step']<k:
            if Path('evidence/stop.json').exists():return
            time.sleep(4)
        start=time.monotonic()
        if k<140000:
            j=rd(f'fast/pairs/{k}.monitor.json')
            vt=j['version'];auto={int(m):q for m,q in j['auto'].items()}
            for m in j['taught']:enroll(m,k,'used')
            for e in j['assist']:
                m=e['map_id']
                if m not in aid:enroll(m,k,'help');aid.add(m)
            for m in set(sum(rd(f'fast/pairs/{k}.priority.json')['shadow'].values(),[])):
                due[k][m].append(['ranking',k-1000])
        else:auto={}
        if k==100000:
            for m,t in auto.items():
                if not t['y']:seen.add(m);enroll(m,k,'first_auto')
            continue
        todo=due.pop(k,{})
        assert set(todo)<=legal and set(auto)<=legal
        st=online(k);v=digest(st)
        if k<140000:assert vt==v
        f=d/f'{k}.csv';meta=d/f'{k}.json'
        missing=sorted(set(todo)-set(auto))
        if meta.exists():
            assert rd(meta)['hash']==sha(f) and rd(meta)['version']==v
            for r in rows(f):auto[int(r['map_id'])]=dict(y=int(r['y']),T=int(r['T']),trace=r['trace'])
        else:
            init(st)
            results=drive([sample(m) for m in missing])
            for r in results:auto[r['m']]=dict(y=r['y'],T=r['T'],trace=r['hash'])
            data=[dict(**ident(m),k=k,version=v,**auto[m],reused=int(m not in missing),triggers=json.dumps(todo[m],separators=(',',':'))) for m in sorted(todo)]
            s.table(f,data)
            report=dict(version=v,hash=sha(f),unique=len(data),requests=sum(map(len,todo.values())),measured=len(results),frames=sum(r['T'] for r in results),seconds=time.monotonic()-start)
            write(meta,report)
            print('F0',k,len(data),len(results),report['frames'],round(report['seconds'],2),flush=True)
        for m,t in auto.items():
            if t['y']:continue
            if m not in seen:enroll(m,k,'first_auto');seen.add(m)
            if m in aid and m not in after:enroll(m,k,'post_help');after.add(m)
    write('evidence/follow_end.json',dict(k=k,success=len(seen),after=len(after),aid=len(aid)))
if __name__=='__main__':main()
