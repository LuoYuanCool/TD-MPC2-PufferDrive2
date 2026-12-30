"""Analysis on already budgeted fixed training probes only. No simulator changes."""
import sim30,sys
from net30 import *
import numpy as np
@torch.inference_mode()
def record(k):
 pi,h=get_actor(k);prev,h0=get_actor(k-1000)
 meta=json.loads((J/f'packet/{k}.json').read_text())
 old=json.loads((J/f'packet/{k-1000}.json').read_text())
 assert h==meta['actor'] and h0==old['actor']
 raw=load(J/f'packet/raw_{k}.pt')
 rows=[]
 for v in meta['sentinel']:
    r=raw[v['idx']]
    v0=next(u for u in old['sentinel'] if u['m']==v['m'])
    assert r['m']==v['m'] and np.array_equal(r['a'],r['p'])
    x=torch.tensor(r['x']);p=state_from_obs(x);z=pi.e(x);z0=prev.e(x)
    def action(m,e):
        return m.head(torch.cat((p,e),-1)).chunk(2,-1)[0].tanh()
    a00=action(prev,z0);a10=action(prev,z);a01=action(pi,z0);a11=action(pi,z)
    # Signed decomposition, averaged over both replacement orders on identical current states.
    E=.5*((a10-a00)+(a11-a01));H=.5*((a01-a00)+(a11-a10))
    assert (E+H-(a11-a00)).abs().max()<1e-6
    def mean(t):return t.mean(0).tolist()
    ap=torch.tensor(r['a']);speed=p[:,2]
    rows.append(dict(k=k,m=r['m'],y=r['y'],prev=v0['y'],T=r['T'],d=float(p[0,:2].norm()),
        v0=float(speed[0]),vmean=float(speed.mean()),min_distance=float(p[:,:2].norm(dim=1).min()),
        brake=float((ap[:,0]<-.99).float().mean()),reverse=float((speed<-.1).float().mean()),
        stop=float((speed.abs()<.5).float().mean()),start_a=ap[0].tolist(),start_prev=a00[0].tolist(),
        recompute_max=float((a11-ap).abs().max()),diff=mean((a11-a00).abs()),E=mean(E.abs()),head=mean(H.abs()),
        mean_E=mean(E),mean_head=mean(H),Z=float((z[:,:512]-z0[:,:512]).norm(dim=-1).mean()),
        flip=float((a11[:,0]*a00[:,0]<0).float().mean())))
 assert len(rows)==24
 atom(J/f'proof/drift_{k}.json',dict(k=k,actor=h,previous=h0,rows=rows),True)
 print(k,sum(r['y']==0 for r in rows),max(r['recompute_max'] for r in rows))
 for s in (True,False):
    v=[r for r in rows if (r['d']<40)==s]
    print('short' if s else 'long',len(v),sum(r['y']==0 for r in v),'speed,brake,reverse,stop,flip,E,head,diff',
        np.mean([[r[n] for n in ['vmean','brake','reverse','stop','flip']]+[r[n][0] for n in ['E','head','diff']] for r in v],0).round(3))
if __name__=='__main__':
 for k in range(int(sys.argv[1]),int(sys.argv[2])+1,1000):record(k)
