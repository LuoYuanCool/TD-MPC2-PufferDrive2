"""Full autonomous driving after a virtual step, from time zero. No evaluation overrides."""
from native23 import *
from lock23 import verify,freeze
def main():
    verify();p=load('evidence/D_adam.json')
    for f,h in p['files'].items():assert fp(f)==h
    ds=load('evidence/A.json');models=torchload('bulk/adam.pt')
    ro=load('rosters/p0.json');bg=ro['wire'][:2]
    not_used=set(ro['blocked_for_R'])-{int(d['map_id']) for d in csv.DictReader(open('tables/screen.csv'))}
    other=sorted(not_used)[:2]
    ids=[d['map_id'] for d in ds]
    assert not set(ids)&set(bg+other)
    freeze('evidence/roll_code.json',dict(code=fp('roll23.py'),bg=bg,extra_disjoint=other))
    bank=Bank(adult=True);pt=torchload('bulk/point.pt')
    install(pt['model'])
    def swap(tag):
        s.m.update(models[tag]);bank.v=hasher(*(s.m[k].numpy() for k in sorted(s.m)))
    swap('off')
    ref={r['m']:r for r in bank.run([sample(m) for m in ids+bg+other],'D_off')}
    rows=[]
    for m in ids:
        for method in ('A0','A1','R'):
            tag=str(m)+'_'+method
            if tag not in models:continue
            swap(tag)
            tests=bank.run([sample(i) for i in [m]+bg+other],'D_after')
            for r in tests:
                i=r['m'];b=ref[i];harm=bool(yes(b) and r['y'] in (1,2))
                assert not nchange(r) and not nchange(b)
                if harm:
                    a=bank.run([sample(i)],'D_check','after_'+tag)[0];swap('off')
                    c=bank.run([sample(i)],'D_check','off_'+str(i))[0]
                    assert eq(a,r) and eq(c,b)
                    swap(tag)
                rows.append(dict(**ident(i),teacher=m,role='same' if m==i else 'background' if i in bg else 'independent',method=method,off=b['y'],on=r['y'],offT=b['T'],onT=r['T'],rescue=int(yes(r) and not yes(b)),loss=int(yes(b) and not yes(r)),verified_harm=int(harm),off_id=b['id'],on_id=r['id'],version=r['version']))
    csvout('after',rows);bank.report('D_done')
    freeze('evidence/roll_done.json',{f:fp(f) for f in ['tables/native.csv','tables/after.csv']})
if __name__=='__main__':main()
