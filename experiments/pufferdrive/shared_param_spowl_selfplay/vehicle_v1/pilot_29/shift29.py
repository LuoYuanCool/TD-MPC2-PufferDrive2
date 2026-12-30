"""Cross-version decomposition on the same training-only states. Does not step an environment or update parameters."""
from sim29 import *
@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    base=130000
    rec=load(J/f'packet/raw_{base}.pt')[:96]
    meta=json.loads((J/f'packet/{base}.json').read_text())
    assert [r['m'] for r in rec]==[q['m'] for q in meta['records']] and all(r['m'] in pool for r in rec)
    x=torch.from_numpy(np.concatenate([r['x'] for r in rec]))
    cuts=np.cumsum([0]+[r['T'] for r in rec])
    p=state_from_obs(x)
    cur,sha0=get_actor(base)
    z=cur.e(x)
    def read(pi,code):return pi.head(torch.cat([p,code],-1)).chunk(2,-1)[0]
    y=read(cur,z).tanh()
    res=[]
    for n in range(120000,140001,1000):
        pi,d=get_actor(n);v=pi.e(x);u=read(pi,v)
        a=u.tanh();em=read(cur,v).tanh();hm=read(pi,z).tanh()
        for axis in range(2):
            def avg(r):
                q=r.float().numpy()
                return float(np.mean([q[i:j].mean() for i,j in zip(cuts,cuts[1:])]))
            b,c=y[:,axis],a[:,axis]
            res.append(dict(k=n,axis=axis,ref=base,actor=d,raw=avg(u[:,axis]),saturation=avg(c.abs()>=.99),
                mean=avg(c),diff=avg((c-b).abs()),sign_change=avg(c*b<0),encoder_only=avg((em[:,axis]-b).abs()),
                head_only=avg((hm[:,axis]-b).abs()),cosine=avg(F.cosine_similarity(z[:,:512],v[:,:512],dim=-1)),
                near_stop=avg(c.abs()<.1)))
    atom(J/'proof/shift130.json',dict(reference=sha0,maps=len(rec),states=len(x),rows=res),True)
    print(len(rec),len(x))
    for r in res:
        if r['k'] in (120000,130000,135000,139000,140000):
            print(r['k'],r['axis'],*(round(r[t],4) for t in ['raw','saturation','mean','diff','sign_change','encoder_only','head_only','cosine']))
if __name__=='__main__':main()
