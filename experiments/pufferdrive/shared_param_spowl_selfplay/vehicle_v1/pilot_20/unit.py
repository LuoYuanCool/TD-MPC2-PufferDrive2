"""CPU tests with synthetic tensors, never eligible for scientific result counting."""
from extra20 import *
from rolling import compact,expand
from tempfile import TemporaryDirectory
from types import SimpleNamespace
def checks():
    torch.set_num_threads(1)
    torch.manual_seed(271)
    for u in range(1,5):
        for v in range(1,5):
            if u+v<4:continue
            pairs=[dict(id=f'{side}.{i}',side=side) for side,q in [('break',u),('rescue',v)] for i in range(q)]
            ids=[[p['id'] for p in slot] for slot in schedule(pairs,0)]
            assert len(ids)==16 and min(map(len,ids))>=1
            assert all(n==4 for n in Counter(i for x in ids for i in x).values())
            assert not any(set(a)&set(b) for a,b in zip(ids,ids[1:]))
    print('SCHEDULE_OK')
    from common_sp import atomic_torch_save
    with TemporaryDirectory(dir=root/'cache') as d:
        p=Path(d)/'resume.pt';n=64
        for i,t in enumerate([15,22,45,65,79,86]):
            r=torch.arange(t).float()
            if t>n:r=torch.cat((r[n:],r[t%n:n]))
            data=dict(gradient_updates=i*10000//4,replay=dict(total_rows=t,capacity=n,fields=dict(x=r.clone())))
            compact(data,p,atomic_torch_save)
            back=expand(load(p)['replay'])
            assert torch.equal(r,back['fields']['x'])
    print('DELTA_FIFO_OK')
    q=Extra.__new__(Extra)
    q.mode='D'
    q.params=[torch.nn.Parameter(torch.randn(40,15)),torch.nn.Parameter(torch.randn(15))]
    q.enc=[torch.nn.Parameter(torch.randn(9,3))]
    opt=torch.optim.Adam([{'params':q.params},{'params':q.enc}],lr=.0003)
    q.seq=torch.tensor(0)
    for name in ['ema','scale','escale','witness']:setattr(q,name,torch.zeros(()))
    for name in ['buf','base','total','rb','eb','eorig']:
        setattr(q,name,[torch.zeros_like(p) for p in (q.enc if name.startswith('e') else q.params)])
    opt.register_step_pre_hook(q.merge)
    for i in range(1,21):
        for p in q.enc+q.params:p.grad=torch.randn_like(p)
        for b in q.rb+q.buf+q.eb:
            if i%2:b.normal_()
            else:b.zero_()
        v=Shadow(opt,q.params);w=Shadow(opt,q.enc)
        opt.step()
        if i%2:
            impact,noise,_=v.measure(q.total,torch._foreach_add(q.base,q.buf),i)
            if i==1:
                # A small gradient can leave the actual FP32 step unchanged.
                off=w.calc(q.eorig)[0]
                if all(torch.equal(a,b) for a,b in zip(off,q.enc)):
                    try:w.measure([p.grad for p in q.enc],q.eorig,i)
                    except AssertionError:print('ZERO_EFFECT_REJECTED')
                    else:raise AssertionError('false positive')
            else:
                step=w.measure([p.grad for p in q.enc],q.eorig,i)
                assert step[0]>step[1]
            assert impact>noise and q.seq==i
            assert abs(float(norm(q.rb)*q.scale/q.ema)-.2)<1e-6
        else:
            assert all(torch.equal(x,y) for x,y in zip(q.total,q.base))
    print('ADAM_OK',int(q.seq))
if __name__=='__main__':checks()
