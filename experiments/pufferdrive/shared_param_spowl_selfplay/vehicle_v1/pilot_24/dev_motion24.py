"""Fixed dev longitudinal/steering diagnostics only. Enforce every previous result and duration."""
from sim24 import *
from eval24 import live
from plan24 import transport
@torch.inference_mode()
def inspect(k,st):
    meta=rd(f'counts/dev/P24C/{k}.json');assert meta['version']==digest(st)
    records=rows(f'counts/dev/P24C/{k}.csv')
    assert sha(f'counts/dev/P24C/{k}.csv')==meta['hash']
    w=init(st,True);started=time.monotonic()
    stack=[]
    def instrument(z,v):
        assert v is s.m
        base=s.oldpi24(z,v)
        d=s.plan(z)[0]
        stack.append((base.numpy(),d.numpy()))
        return transport(base,d)
    s.pi=instrument
    result=[]
    raw=[]
    for offset in range(0,len(records),48):
        stack.clear();ids=records[offset:offset+48]
        group=[ident(int(i['map_id'])) for i in ids]
        u=s.rollout(group,s.TROOT,w,record=True)
        pre=np.zeros_like(u['a']);shift=pre.copy()
        for t,(b,d) in enumerate(stack):
            valid=u['end']>t
            pre[valid,t]=b;shift[valid,t]=d
        for j,r in enumerate(ids):
            n=int(u['end'][j]);assert n==int(r['steps']) and u['y'][j]==int(r['y'])
            m=int(r['map_id']);a=u['a'][j,:n];b=pre[j,:n];d=shift[j,:n];motion=u['motion'][j,:n]
            assert np.array_equal(a,(1-abs(d))*b+d)
            assert np.allclose(u['x'][j,:n,2]*100,motion[:,2],atol=1.e-5)
            v=motion[:,2]
            h=dict(**ident(m),k=k,y=int(u['y'][j]),steps=n,mean_v=float(v.mean()),slow=int((abs(v)<.5).sum()),reverse=int((v<-.5).sum()),trace=hasher(a))
            for i,name in enumerate(['long','steer']):
                y=a[:,i]
                for col,x in dict(first=y[0],base_first=b[0,i],flips=(y[1:]*y[:-1]<-.81).sum(),sat=(abs(y)>=.999).sum(),base_sat=(abs(b[:,i])>=.999).sum(),exact=(abs(y)==1).sum(),neg=(y<-.999).sum(),pos=(y>.999).sum(),move=abs(y-b[:,i]).mean(),d=abs(d[:,i]).mean(),amp=abs(y).mean(),near_limit=(abs(d[:,i])>.9).sum()).items():
                    h[name+'_'+col]=float(x)
            result.append(h);raw.append(np.column_stack((np.full(n,m,dtype=np.float32),np.arange(n,dtype=np.float32),a,b,d,v)))
    target=Path(f'tables/dev_motion_{k}.csv')
    s.table(target,result)
    np.savez_compressed(f'tables/dev_actions_{k}.npz',x=np.vstack(raw),columns=np.array(['map_id','frame','long','steer','base_long','base_steer','d_long','d_steer','v']))
    write(f'evidence/dev_motion_{k}.json',dict(k=k,policy=meta['version'],match=True,count=len(result),steps=sum(r['steps'] for r in result),seconds=time.monotonic()-started,hash=sha(target)))
    print('MOTION',k,len(result),time.ctime())
if __name__=='__main__':
    l=lock('motion')
    freeze('motion',['dev_motion24.py','sim24.py','plan24.py','collect17.py'])
    for k in [100000,110000,120000,130000,140000]:
        while not Path(f'counts/dev/P24C/{k}.json').exists():
            if Path('evidence/stop.json').exists():sys.exit()
            time.sleep(5)
        if not Path(f'evidence/dev_motion_{k}.json').exists():inspect(k,live(k) if k>100000 else with_plan(get('fast/parent.pt')))
