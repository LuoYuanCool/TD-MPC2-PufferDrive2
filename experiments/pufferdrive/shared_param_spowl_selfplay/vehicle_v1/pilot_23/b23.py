"""B. Same autonomous entry for each comparison. Selection side has no access to the evaluation distortions."""
from native23 import *
from lock23 import freeze,verify
def options(b,a,q):
    n=len(a);u=np.array([[1.,0.],[0.,1.],[1.,1.],np.where(a[0]>=b['a'][q],1.,-1.)],'f')
    C=[np.clip(a*k,-1,1) for k in (.90,.75,1.10,.5)]+[a[:1],a[:3],np.r_[a[:1],a[:-1]],np.r_[a[1:],a[-1:]]]
    R=[np.tile(d*.18*sign,(min(n,k),1)) for k,d in zip([1,3,6,n],u) for sign in [1,-1]]
    m=b['m']
    for method,options in [('C',C),('R',R)]:
        seen=set()
        for i,w in enumerate(options):
            tag=(len(w),hasher(w))
            if tag in seen:continue
            seen.add(tag)
            yield method,i,tape(m,q,w,'R' if method=='R' else 'fixed')
def queries(bank,ds):
    out=[]
    for d in sorted(ds,key=lambda r:(r['L']<=6,r['idx'])):
        if not d['focus']:continue
        L=d['L'];m=d['map_id'];a=bank.cache[d['A1']];b=bank.cache[d['auto']]
        u=min(3,L-1)
        for dt in dict.fromkeys([u,1,3,6]):
            if dt>=L:continue
            q=d['e']+dt;ok=b['T']>q
            out.append(dict(**ident(m),L=L,e=d['e'],delta=dt,primary=int(dt==u),q=q,reached=int(ok),left=L-dt,auto=d['auto'],old=d['A1'],oldx=hasher(a['x'][q]),x=hasher(b['x'][q]) if ok else '',same=int(np.array_equal(a['x'][q],b['x'][q])) if ok else -1,pre=hasher(b['a'][:q]),motion=b['motion'][q].tolist() if ok else [],truncated=0))
    return out
def main():
    verify();freeze('evidence/B_code_v2.json',{f:fp(f) for f in ['b23.py','evidence/A.json','tables/screen.csv','tables/bounds.csv']})
    bank=Bank();val=bank.cache
    ds=load('evidence/A.json');dd={d['map_id']:d for d in ds}
    Q=queries(bank,ds);rows=[];winners=[];demos=[];plan=[]
    for prim in (1,0):
        I=[z for z in Q if z['primary']==prim]
        if not prim:
            # Bound worst case consumption incl. a 90% replay and a clean tape verification.
            spent=sum(r['stage'].startswith(('wire','A_','B_main')) for r in val.values())
            room=(10500-spent-2600)//36
            for z in I[max(0,room):]:z['truncated']=1
            I=I[:max(0,room)]
        tag='B_main' if prim else 'B_sens'
        jobs=[];aux=[]
        for z in I:
            m=z['map_id'];d=dd[m];q=z['q'];b=val[z['auto']]
            if not z['reached']:continue
            for method in ['B0','B1']:
                a=val[d['A'+method[-1]]]['a'][q:d['t']+1]
                jobs.append(tape(m,q,a));aux.append((z,method,0))
            for method,i,j in options(b,a,q):
                jobs.append(j);aux.append((z,method,i))
        result=bank.run(jobs,tag+'_trial')
        local=[];seen=defaultdict(set);test=[];check=[];fitted=[]
        for (z,method,i),r in zip(aux,result):
            m=z['map_id'];q=z['q'];b=val[z['auto']];prefix(b,r,q)
            assert not changed(r)[q+z['left']:].any()
            k=(m,q,method);dup=int(r['hash'] in seen[k] or eq(b,r));seen[k].add(r['hash'])
            delta=np.flatnonzero(changed(r));j=int(delta[0]) if len(delta) else -1
            h=count(r);end=q+h
            off=float(np.linalg.norm(r['a'][q:end]-r['pi'][q:end],axis=1).mean())
            clean=bool(yes(r) and j>=q and not dup and h==r['L'])
            row=dict(**ident(m),primary=prim,L=z['L'],delta=z['delta'],q=q,method=method,i=i,id=r['id'],y=r['y'],T=r['T'],plan=r['L'],cover=h,changed=nchange(r),first=j,duplicate=dup,complete=int(h==r['L']),clean=int(clean),deviation=off,mix='',my=-1,MT=0,replay='',cost=r['T'],runs=1,seconds=r['seconds'],rank='',frames=0,unique=0,elapsed=0.)
            if clean:
                # Only R advances to the first effective actor label. Fixed tapes start exactly at q.
                j=j if method=='R' else q
                prefix(b,r,j)
                test.append(tape(m,q,r['a'][q:end],'mix'))
                check.append(tape(m,j,r['a'][j:end]))
                fitted.append(row)
            local.append(row)
        for row,g,h in zip(fitted,bank.run(test,tag+'_mix'),bank.run(check,tag+'_check','tape_replay')):
            r=val[row['id']];assert eq(r,h)
            prefix(val[dd[row['map_id']]['auto']],g,row['q'])
            row.update(mix=g['id'],my=g['y'],MT=g['T'],replay=h['id'],cost=row['T']+g['T']+h['T'],runs=3,seconds=row['seconds']+g['seconds']+h['seconds'])
        group=defaultdict(list)
        for r in local:
            k=(r['map_id'],r['q'],r['method']);v=group[k]
            r.update(frames=(v[-1]['frames'] if v else 0)+r['cost'],unique=(v[-1]['unique'] if v else 0)+1-r['duplicate'],elapsed=(v[-1]['elapsed'] if v else 0)+r['seconds'])
            v.append(r)
        rows+=local
        for z in I:
            m=z['map_id'];q=z['q'];b=val[z['auto']];d=dd[m]
            ends=[group[m,q,k][-1] for k in ('C','R')] if z['reached'] else []
            limits={k:min([v[k] for v in ends],default=0) for k in ['frames','unique','elapsed']}
            for method in ['B0','B1','C','R']:
                vs=group[m,q,method]
                variants=['full']+(['frames','unique','elapsed'] if prim and method in ['C','R'] else [])
                for rule in variants:
                    pool=[r for r in vs if rule=='full' or r[rule]<=limits[rule]]
                    # Fixed suffix is applied even when it fails. Search methods fallback to autonomy.
                    clean=[r for r in pool if r['clean']]
                    win=min(clean,key=lambda r:(r['my']!=0,r['my'] in [1,2],r['changed'],r['deviation'],r['i'])) if clean else None
                    selected=win if method in ('C','R') else (pool[0] if pool else None)
                    r=val[selected['id']] if selected else b
                    fallback='unreached' if not z['reached'] else 'capped' if not pool else 'unsolved' if not selected else ''
                    winners.append(dict(**ident(m),primary=prim,delta=z['delta'],q=q,method=method,rule=rule,L=z['L'],id=r['id'],y=r['y'],T=r['T'],changed=nchange(r),cover=count(r),fallback=fallback,i=selected['i'] if selected else -1,mix=selected['mix'] if selected else '',my=selected['my'] if selected else -1,attempts=len(pool),unique=sum(1-v['duplicate'] for v in pool),runs=sum(v['runs'] for v in pool),frames=sum(v['cost'] for v in pool),seconds=sum(v['seconds'] for v in pool),clean=len(clean)))
                    if win and method=='R' and prim and rule=='full':
                        j=win['first'];u=val[win['replay']];prefix(b,u,j)
                        assert eq(r,u) and yes(r) and j>=q and not changed(u)[:j].any() and u['t']==j
                        demos.append(dict(**ident(m),demo_id=f'100000.{m}.{j}.'+hasher(b['x'][j],u['a'][j])[:16],step=100000,version=sha,x=b['x'][j],xhash=hasher(b['x'][j]),prefix=hasher(b['a'][:j]),requested=q,q=j,current=b['a'][j],target=u['a'][j],future=count(u)-1,remaining_changes=nchange(u)-1,source='R',old=d['source'],L=d['L'],delta=z['delta'],id=u['id'],live=r['id'],mix=win['mix'],my=win['my'],T=u['T'],permit_train=False,permit_value=False))
        bank.report(tag+'_locked')
    csvout('entry',Q);csvout('candidates',rows);csvout('selected',winners)
    save('bulk/actor_demo.pt',demos)
    csvout('demo',[{k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in d.items() if k!='x'} for d in demos])
    # No old label is copied into demo. Read-only original rank packet remains separate.
    dump('evidence/winners.json',winners)
    freeze('evidence/locked_selection.json',{f:fp(f) for f in ['evidence/winners.json','tables/selected.csv','tables/candidates.csv','tables/entry.csv','bulk/actor_demo.pt']})
    print('B DONE',len(Q),len(demos),len(rows))
if __name__=='__main__':main()
