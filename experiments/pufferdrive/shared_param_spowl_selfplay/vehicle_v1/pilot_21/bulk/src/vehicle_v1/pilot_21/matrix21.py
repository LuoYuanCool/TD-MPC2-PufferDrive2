"""Separate frozen labels from labels obtained by executing the same actions under a different continuation."""
from panel21 import *
def score(versions,banks):
    matrix=[];summ=[];rank=[];err=[];cross=[];compare=[]
    def hits(d,y):return dict(win=int((d*y>0).sum()),tie=int((d*y==0).sum()),loss=int((d*y<0).sum()),active=len(d),rate=float((d*y>0).mean()) if len(d) else None)
    for name in banks:
        pool={};anchor=None
        for a in versions:
            k=50000 if a=='H' else 140000
            p=R/f'diag/{a}/{k}_diagnostic_{name}.csv'
            assert get(p.with_suffix('.json'))['csv']==digest(p)
            q=read(p)
            ids=[r['sid'] for r in q]
            if anchor is None:anchor=ids
            assert ids==anchor
            fn=p.with_name(p.stem+'_conditional.csv')
            if fn.exists():
                extra=read(fn)
                for row,t in zip(q,extra,strict=True):
                    assert row['sid']==t['sid']
                    for v in ['good','bad']:row['native_'+v]=t['J_'+v]
            pool[a]=q
        for j,uid in enumerate(anchor):
            common=pool[versions[0]][j]
            line=dict(bank=name,sid=uid,mid=common['mid'],scenario=common['scenario'],track=common['track'],side=common['side'],source_y_bad=common['y'])
            for a,tab in pool.items():
                e=tab[j];assert [e['mid'],e['scenario'],e['track']]==[common['mid'],common['scenario'],common['track']]
                for ty in ['yg','yb','prefix','autonomous']:line[a+'_'+ty]=e[ty]
            matrix.append(line)
        for a,tab in pool.items():
            for side in ['rescue','break','all']:
                z=[r for r in tab if side=='all' or r['side']==side]
                y=np.array([[int(r['yg']),int(r['yb'])] for r in z])
                o=(y==0).astype(int)
                sign=o[:,0]-o[:,1]
                ids=[r['sid'] for r in z]
                prefix=np.array([int(r['prefix']) for r in z])
                init=np.array([int(r['autonomous']) for r in z])
                hdr=dict(bank=name,actor=a,side=side)
                summ.append(dict(**hdr,n=len(z),original_order=(sign==1).sum(),flipped=(sign==-1).sum(),
                   both_success=o.all(1).sum(),both_failed=(~o.any(1)).sum(),auto=(init==0).sum(),auto_crash=acc(init).sum(),prefix=(prefix==0).sum()))
                codes=['real_P','record_P','free_P','real_V','record_V','free_V','J','dist','risk','drive']
                if 'native_good' in z[0]:codes.append('native')
                for code in codes:
                    ok=np.array([r[code+'_good']!='' for r in z])
                    f=np.array([[float(r[code+'_'+s]) for s in ['good','bad']] for r,k in zip(z,ok) if k])
                    if not len(f):continue
                    assert np.isfinite(f).all()
                    d=(f[:,0]-f[:,1])*(-1 if code in ['dist','risk'] else 1)
                    sign1=sign[ok];cur=sign1!=0
                    for target in ['fixed','current']:
                        fixed=target=='fixed'
                        ranks=hits(d,np.ones_like(sign1)) if fixed else hits(d[cur],sign1[cur])
                        rank.append(dict(**hdr,metric=code,labels=target,**ranks))
                        if code.endswith('_P'):
                            goal=np.broadcast_to([1,0],f.shape) if fixed else o[ok]
                            err.append(dict(**hdr,metric=code,labels=target,n=f.size,brier=np.square(f-goal).mean(),mae=abs(f-goal).mean(),mean=f.mean(),actual=goal.mean()))
            for b,t in pool.items():
                if b==a:continue
                def signval(r):return int(r['yg']=='0')-int(r['yb']=='0')
                signs=np.array([signval(r) for r in t])
                for code in ['dist','real_P','free_P','record_P','J','native']:
                    if code+'_good' not in tab[0]:continue
                    idx=[i for i,r in enumerate(tab) if signs[i] and r[code+'_good']!='']
                    d=np.array([(float(tab[i][code+'_good'])-float(tab[i][code+'_bad']))*(-1 if code=='dist' else 1) for i in idx])
                    cross.append(dict(bank=name,scorer=a,labels=b,metric=code,**hits(d,signs[idx])))
        if 'D' in pool and 'A' in pool:
            for b in ['D20','A']:
                for code in ['real_P','record_P','free_P','dist','J','native']:
                    if code+'_good' not in pool['D'][0]:continue
                    ix=[i for i,r in enumerate(pool['D']) if r[code+'_good']!='']
                    def mat(a):
                        return np.array([[float(pool[a][i][code+'_'+s]) for s in ('good','bad')] for i in ix])
                    u,v=mat('D'),mat(b)
                    def hit(x):return ((x[:,0]-x[:,1])*(-1 if code=='dist' else 1)>0).astype(float)
                    gain=ci((hit(u)-hit(v))*100)
                    errd=ci((((u-[1,0])**2-(v-[1,0])**2).mean(1))) if code.endswith('_P') else [None]*3
                    compare.append(dict(bank=name,reference=b,metric=code,n=len(ix),pp=gain[0],lo=gain[1],hi=gain[2],brier=errd[0],low=errd[1],high=errd[2]))
    for f,rows in [('matrix',matrix),('drift',summ),('rank',rank),('errors',err),('cross_rank',cross),('paired_fixed',compare)]:
        if rows:write(out/f'{f}.csv',rows)
    print('MATRIX',len(matrix),'outcomes',len(versions)*len(matrix)*2)
if __name__=='__main__':score(['H',*arms],['50000','D20_140000','A_140000','D_140000'])
