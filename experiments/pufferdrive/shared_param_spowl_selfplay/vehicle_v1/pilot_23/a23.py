"""A. Collect F-style fork boundaries in the locked order, with no outcome-dependent rebalancing."""
from native23 import *
def bracket(bank,bs,wins):
    c=[dict(m=r['m'],e=r['t'],lo=r['t'],hi=min(r['t']+r['L'],r['T']),seed=r,low=bs[r['m']],high=r) for r in wins]
    def job(d,u):return tape(d['m'],d['e'],d['seed']['a'][d['e']:u])
    while True:
        work=[(d,(d['lo']+d['hi'])//2) for d in c if d['lo']+1<d['hi']]
        if not work:break
        for (d,u),r in zip(work,bank.run([job(d,u) for d,u in work],'A_locate')):
            if yes(r):d.update(high=r,hi=u)
            else:d.update(low=r,lo=u)
    rr=bank.run([job(d,u) for d in c for u in [d['lo'],d['hi']]],'A_repeat','boundary')
    jobs=[]
    for d,l,g in zip(c,rr[::2],rr[1::2]):
        e=d['e'];t=d['lo'];b=bs[d['m']]
        assert eq(d['low'],l) and eq(d['high'],g) and not yes(l) and yes(g)
        prefix(b,g,e);prefix(l,g,t)
        assert count(g)==t-e+1 and count(l)==t-e and np.array_equal(l['a'][t],l['pi'][t])
        assert not changed(g)[t+1:].any() and not changed(l)[t:].any()
        for z in (.5,.25):
            a=g['a'][e:t+1].copy();a[-1]=l['a'][t]+z*(g['a'][t]-l['a'][t])
            jobs.append(tape(d['m'],e,a))
    small=bank.run(jobs,'A_shrink')
    out=[]
    for d,l,g,h,j in zip(c,rr[::2],rr[1::2],small[::2],small[1::2]):
        e=d['e'];t=d['lo'];m=d['m'];b=bs[m]
        assert np.linalg.norm(g['a'][t]-l['a'][t])>=1e-6
        f,p=1.,g
        for z,r in zip([.5,.25],[h,j]):
            prefix(l,r,t)
            if yes(r) and np.linalg.norm(r['a'][t]-l['a'][t])>=1.e-6:f,p=z,r
        out.append(dict(**ident(m),source=d['seed']['how'],e=e,t=t,L=t-e+1,y=b['y'],T=b['T'],auto=b['id'],seed=d['seed']['id'],low=l['id'],A0=p['id'],A1=g['id'],half=h['id'],quarter=j['id'],fraction=f,changed=nchange(g),shrunk_changed=nchange(p),different=int(changed(g)[e]),end=g['T'],prefix=hasher(b['a'][:e]),boundary=hasher(g['x'][t])))
    return out
def collect(bank):
    data=list(csv.DictReader(open('tables/pool.csv')))
    H=hist();c=object.__new__(Cycle);c.rng=np.random.default_rng(seed+1)
    out=[];screen=[];n=0
    for block in range(16):
        records=data[block*64:(block+1)*64]
        order=[int(r['map_id']) for r in records]
        bs={r['m']:r for r in bank.run([sample(m) for m in order],'A_auto')}
        old=sorted([m for m in order if 'tape' in H.get(m,{})],key=lambda m: not H[m]['y'])[:32]
        jobs=[tape(m,0,H[m]['tape'],'old') for m in old if not yes(bs[m])]
        rest=[m for m in order if m not in old]
        for i,m in enumerate(rest):
            if i>=24:jobs.append(c.trial(bs[m],i+8));continue
            t=12*((i//8)%2)
            jobs.append(sample(m,t,3,'near',.18*np.array([math.cos(i*math.pi/4),math.sin(i*math.pi/4)],'f')))
            jobs.append(sample(m,t,3,'wide',c.rng.uniform(-1,1,2).astype('f')))
        offers={}
        for r in sorted(bank.run(jobs,'A_F'),key=lambda r:(r['how']!='old',r['L'])):
            m=r['m'];b=bs[m]
            if r['how']=='old':assert yes(r)
            if r['t']>=b['T']:assert eq(b,r);continue
            prefix(b,r,r['t'])
            if yes(r) and not yes(b):offers.setdefault(m,r)
        group=bracket(bank,bs,list(offers.values()))
        regular=[r['map_id'] for r in group][:4]
        pref=[r['map_id'] for r in group if r['source']!='old'][:2]
        quota=(pref+[r['map_id'] for r in group if r['map_id'] not in pref])[:4]
        for m,row in zip(order,records):
            b=bs[m];d=next((r for r in group if r['map_id']==m),None)
            screen.append(dict(**row,y=b['y'],T=b['T'],id=b['id'],offer=int(m in offers),source=offers[m]['how'] if m in offers else '',F=int(m in regular),S=int(m in quota)))
            if d:
                d.update(block=block,idx=int(row['idx']),layer=row['layer'],F=int(m in regular),S=int(m in quota),focus=int(n<64 and d['L']>1))
                n+=d['focus'];out.append(d)
        print('A',block,len(screen),len(out),n,sum(r['focus'] and r['L']>6 for r in out),len(bank.cache),time.ctime())
        if n==64:break
    bank.report('A_done')
    csvout('screen',screen);csvout('bounds',out)
    dump('evidence/A.json',out)
    return out
if __name__=='__main__':
    from lock23 import verify
    verify();collect(Bank())
