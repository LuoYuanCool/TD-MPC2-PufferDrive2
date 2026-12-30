from sim24 import *
def run():
    mutex=lock('p0eval')
    freeze('probe_eval',['probe_eval.py','sim24.py','evidence/probe_data.json','rosters/probe.json','fast/probe/handover.pt'])
    hand=get('fast/probe/handover.pt')
    for a,n in [('P',0)]+[(a,n) for a in 'ABC' for n in (256,512)]:
        if a=='P':st=get('fast/parent.pt')
        else:
            f=Path(f'fast/probe/{a}/{n}.pt')
            while not f.exists():time.sleep(5)
            g=get(f);assert g['k']==n and g['arm']==a and digest(g['model'])==g['version'] and g['batch']==rd('evidence/probe_data.json')['batch']
            st=g['model']
        ev('probe',a,n,st,a in ('B','C'))
        target=Path('tables')/f'P0_{a}{n}_release.csv'
        if target.exists():continue
        init(st,a in ('B','C'))
        jobs=[]
        for m,r in hand.items():
            u,b=r['interval']
            for j in sorted({0,u,b,*[b-v for v in (1,3,6,12) if b>v]}):
                jobs.append(full(m,r['a'][:j]) if j else sample(m))
        rows0=[]
        for r in drive(jobs):
            m=r['m'];u,b=hand[m]['interval']
            rows0.append(dict(**ident(m),arm=a,k=n,prior=b,failed=u,help=r['L'],actual=changes(r),y=r['y'],steps=r['T'],hash=r['hash']))
        s.table(target,rows0)
    write('evidence/probe_eval.json',dict(status='complete',committed=0))
if __name__=='__main__':run()
