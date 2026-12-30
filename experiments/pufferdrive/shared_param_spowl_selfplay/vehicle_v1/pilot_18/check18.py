"""Preflight only, no training experiment. Historical tensors are used only in this separate quick directory."""
import tempfile
from sim18 import *
from guard18 import Guard,prepare
from formal18 import replay
from learn18 import balanced_raw,frame_tags
from traj17 import windows,subset,native_check
import correct17 as old
import copy

def test():
    m=frozen(P)
    cache=get(P/'cache.pt')
    first=get(P/'data0.pt')
    second=get(ROOT/'quick/F/data1.pt')
    groups={int(r['map_id']):r for r in read(P/'base.csv')}
    q=ROOT/'quick/check'
    q.mkdir(exist_ok=True)
    if not (q/'bank.pt').exists():prepare(groups,cache,first,m,q/'bank.pt')
    bank=get(q/'bank.pt')
    parts=[first,second]
    d,split=replay(parts)
    w=windows(d)
    native_check(d,w)
    assert split==len(second['demo']['a']) and d['n'].sum()==len(d['z'])
    tag=frame_tags(d,groups)
    w['weight']*=tag[w['ix']]
    assert (w['weight'][~tag[w['ix']]]==0).all()
    ck=get(P/'warm.pt')
    model={k:v.detach().clone().requires_grad_() for k,v in ck['head'].items()}
    opt=torch.optim.Adam(model.values(),lr=3.e-5)
    opt.load_state_dict(ck['optim'])
    baseline=Guard(bank,[first],model)
    for j in range(4):
        # Exercise the measurement hook with synthetic gradients, including historical momentum.
        for p in model.values():p.grad=torch.zeros_like(p)
        baseline.step(model,opt,j)
    baseline.finish(q,1)
    limits=load(q/'limits.json')
    # Force a tighter diagnostic threshold in memory, not used by any experiment.
    ctrl=Guard(bank,parts,model,limits)
    ctrl.eps.zero_()
    ctrl.slack.fill_(2.e-6)
    orig=[p.clone() for p in model.values()]
    opt0=copy.deepcopy(opt.state_dict())
    for p in model.values():p.grad=torch.zeros_like(p)
    model['_pi.2.bias'].grad[1]=1.
    ctrl.step(model,opt,0)
    rate=ctrl.trace[0]['scale']
    moved=[v.detach().clone() for v in model.values()]
    state=copy.deepcopy(opt.state_dict())
    opt.load_state_dict(opt0)
    for p,v in zip(model.values(),orig):p.data.copy_(v)
    opt.param_groups[0]['lr']*=rate
    opt.step()
    diff=max(float((v-p.detach()).abs().max()) for p,v in zip(model.values(),moved))
    assert diff<1.e-6 and 0<rate<1 and ctrl.trace[0]['max_after']<=0
    assert all(torch.equal(v[k],state['state'][i][k]) for i,v in opt.state_dict()['state'].items() for k in v)
    print('smoke passed',ctrl.ns,ctrl.trace[0],diff,flush=True)

if __name__=='__main__':test()
