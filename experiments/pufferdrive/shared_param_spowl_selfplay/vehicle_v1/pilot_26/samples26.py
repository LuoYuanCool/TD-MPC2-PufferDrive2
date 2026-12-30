from base26 import *
from itertools import cycle
import subprocess
def window(k,state=None,cache=None):
 dest=root/'packets';b=k//1000*1000
 if not (dest/f'{b}.pt').exists():
    subprocess.run(['bash','cmd26.sh','packet26.py',str(b)],cwd=HOME,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),check=True)
 packet=get(dest/f'{b}.pt')
 assert packet['run']==RUN and packet['k']==b and packet['sha']==digest(online(b))
 return Samples(packet,k,cache)
class Samples:
 def __init__(self,p,k,cache):
    self.p=p;self.b=b=p['k'];self.schedule=p['schedule']
    self.sol=get(root/f'packets/{b}.solutions.pt')
    h=p['memory'];hist=h['hist']
    valid={m:z for m,z in hist.items() if 'first' in z and h['hold'].get(m,0)<=b}
    keys={(m,z[v]) for m,z in hist.items() for v in ['last','stable'] if v in z}
    prev=cache if cache is not None else {}
    data={a:prev[a] for a in keys.intersection(prev)}
    for t in sorted({t for m,t in keys-data.keys()}):
        pack=get(root/f'packets/{t}.auto.pt')
        data.update({(m,t):r for m,r in pack.items() if (m,t) in keys})
    assert keys==data.keys() and set(valid)<=roster()[0]
    self.data=data
    # Every round starts from a fixed shuffle. A row holds one original successful trajectory per map.
    g=rng(b,0,71)
    pools=[g.permutation([m for m in valid if c in valid[m]]).tolist() for c in ('last','stable','lost')]
    streams=[cycle(q) for q in pools];plan=[];cursor=0
    for _ in range(1000):
        row={}
        for j in range(18):
            if len(row)>=min(4,len(valid)):break
            u=cursor%3;cursor+=1
            if not pools[u]:continue
            m=next(streams[u]);v=valid[m];ver=v['stable'] if u==1 else v['last']
            row.setdefault(m,(ver,u))
        if len(row)<min(4,len(valid)):
            for m in pools[0]:
                row.setdefault(m,(valid[m]['last'],0))
                if len(row)==4:break
        plan.append(row)
    self.plan=plan
 def batch(self,s,d):
    i=s-1-self.b;items=[]
    for m,(t,u) in self.plan[i].items():
        r=self.data[m,t];T=r['T']
        assert r['y']==0 and r['m']==m
        g=rng(s,m,72);ix=np.floor((np.arange(min(T,8))+g.random(min(T,8)))*T/min(T,8)).astype(int)
        items.append((r,ix,dict(m=m,t=t,layer=u,ix=ix.tolist())))
    out={}
    if items:out['K']=pack(items,d)
    if s in self.schedule:
        m=self.schedule[s];p=self.sol[m]
        j=sum(1 for a,q in self.schedule.items() if a<s and q==m)
        assert j<16 and 1<=s-self.b<=1000
        name=p['chosen']
        if j%4==3:name='full'
        elif j%4==2 and 'switch' in p['variants']:name='switch'
        r=p['full'] if name=='full' else p['variants'][name];T=r['T']
        assert r['y']==0 and r['m']==m
        g=rng(s,m,73);cuts=np.array([j*T//4 for j in range(5)])
        if T<=16:ix=np.arange(T)
        else:
            groups=[np.arange(a,z) for a,z in zip(cuts,cuts[1:])]
            anchor=[int(g.choice(a)) for a in groups]
            if name=='switch':
                where=np.flatnonzero(np.any(r['pi']!=r['a'],axis=1))
                if len(where) and int(where[0]) not in anchor:anchor.append(int(where[0]))
            remaining=np.setdiff1d(np.arange(T),anchor)
            w=p['weights'] if name=='full' else np.ones(4)
            weights=np.repeat(w/np.diff(cuts),np.diff(cuts))[remaining]
            ix=np.sort(np.r_[anchor,g.choice(remaining,16-len(anchor),replace=False,p=weights/weights.sum())])
        out['N']=pack([(r,ix,dict(m=m,t=self.b,old=p['old'],use=j+1,name=name,ix=ix.tolist()))],d)
    return out
def pack(items,d):
 x,a,w,meta=[],[],[],[]
 for r,ix,info in items:
    x.append(r['x'][ix]);a.append(r['a'][ix]);w.extend([1/(len(items)*len(ix))]*len(ix));meta.append(info)
 return (torch.as_tensor(np.vstack(x),device=d),torch.as_tensor(np.vstack(a),device=d),torch.tensor(w,device=d),meta)
