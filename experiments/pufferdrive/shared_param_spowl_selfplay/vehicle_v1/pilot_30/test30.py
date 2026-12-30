"""Frozen packet-0 numerical and routing tests. CPU only."""
import sim30
from segment30 import *
from net30 import *
from math30_reference import reference,gate30
from direction30 import calc
from clock30 import due,stage,make_plan
def test():
    torch.set_num_threads(1)
    reference()
    v=load(J/'packet/0.pt');raw=load(J/'packet/raw_0.pt')
    assert v['request']['mem']['hist']=={}
    for r in v['teach']:
        base=next(u for u in raw if u['category']=='center' and u['m']==r['m'])
        if r['group']=='N' and r['windows']:break
    w=r['windows'][0];t=w['t'];b=raw[w['idx']]
    assert not b['y'] and base['y'] and b['tail']>0 and b['begin']==t
    assert np.array_equal(base['x'][:t+1],b['x'][:t+1]) and np.array_equal(b['a'][b['end']:],b['p'][b['end']:])
    assert max(starts(b))<=b['T']-4 and not starts(dict(b,T=3))
    assert all(z['idx']!=w['idx'] for z in raw if z['category']=='direction')
    x=torch.tensor(b['x'][t:t+4][None],dtype=torch.float64,requires_grad=True)
    a=torch.tensor(b['a'][t:t+3][None],dtype=torch.float64)
    phys=state_from_obs(x.detach())
    drift=(kinematics(phys[:,:3],a)-phys[:,1:]).abs().amax((0,1))
    assert drift.max()<.005
    pi,h=get_actor(0);pi.double()
    dyn=load(J/'snap/f0.pt')['model'].double()
    obs=pi(x[:,0]).tanh().detach();values={}
    for mode in ['F','P','cut']:
        val,h,e,acts,tape=roll(pi,dyn,x,None,mode,first=obs,independent=True)
        cr=derivative(h[:,2],acts[0]);der=derivative(val,acts[0])
        if mode=='cut':assert cr.norm()==0
        else:
            assert cr.norm()>0
            for axis in (0,1):
                da=torch.zeros_like(obs);da[0,axis]=1e-5
                vals=[roll(pi,dyn,x,None,mode,first=obs+sg*da,tape=tape if mode=='P' else None)[0] for sg in [1,-1]]
                torch.testing.assert_close(der[:,axis],(vals[0]-vals[1])/2e-5,rtol=2e-5,atol=1e-7)
        values[mode]=dict(J=float(val.detach()),cross=cr.tolist(),der=der.tolist())
    params=list(pi.head.parameters())
    def gradient(q):
        row=dict(x=x.detach()[0].numpy(),a=a[0].numpy(),mask=np.array([True,False]),q=q,info={})
        loss,cross,lab,_=segment(pi,dyn,[row],'cpu',True)
        g=torch.autograd.grad(loss['seg'].sum(),params)
        assert cross>0
        assert all(u.grad is None for u in list(dyn.parameters())+list(pi.e.parameters()))
        for name,g0 in zip(dict(pi.head.named_parameters()),g):
            if g0.shape[0]==4:assert g0[1:].count_nonzero()==0,name
        return torch.cat([u.flatten() for u in g])
    p,f,h=map(gradient,[0.,1.,.25])
    torch.testing.assert_close(h,p*.75+f*.25)
    assert (f-p).norm()>0 and x.grad is None
    # The true successor order matters, while the same pairs in a different order do not affect point learning.
    from operators30 import point_loss
    mu=pi(x[:,:3])
    z=[0,2,1]
    torch.testing.assert_close(point_loss(mu,a,torch.ones_like(a)),point_loss(mu[:,z],a[:,z],torch.ones_like(a)))
    assert abs(roll(pi,dyn,x[:,[0,2,1,3]],None,'P')[0].item()-values['P']['J'])>1.e-5
    for role in ('gate','audit'):
        assert [calc(v['gate']['rows'][:24],a,role) for a in (0,1)]==v['gate'][role]
    out=dict(run=RUN,actual=values,physical_max=drift.tolist(),root=t,idx=b['idx'],m=b['m'],N_tail=b['tail'],
            difference=float((f-p).norm()),toy=True,clock=[(s,due(s),stage(s)) for s in [1,1000,1001,1008,1009,100000,100001,300000,300001,310000,310001,330000,330001,349985,349993,350000]])
    atom(J/'proof/numerical.json',out,True)
    print('PASS NUMERICAL',out)
if __name__=='__main__':test()
