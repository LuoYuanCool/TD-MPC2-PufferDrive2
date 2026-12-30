"""Replay-free diagnostics on the actual, already charged directional forks, without adjusting a gate."""
import sim30
from segment30 import *
from net30 import *
import sys
def diagnose(k):
 pi,h=get_actor(k);meta=json.loads((J/f'packet/{k}.json').read_text())
 d=load(J/f'snap/f{k}.pt')
 assert d['run']==RUN and meta['gate']['fhash']==digest(d['model']) and h==meta['actor']
 dyn=d['model']
 b=load(J/f'packet/raw_{k}.pt');rows=[]
 with torch.no_grad():
    for slot,z in enumerate(meta['gate']['rows'][:24]):
        if 'D' not in z:continue
        r,p,q=[b[z[a]] for a in ('ref','plus','minus')]
        t=z['t'];j=z['axis']
        assert all(t in starts(v) and v['m']==z['m'] for v in (r,p,q))
        assert all(np.array_equal(r['x'][:t+1],v['x'][:t+1]) and np.array_equal(r['a'][:t],v['a'][:t]) for v in (p,q))
        x=torch.tensor(np.stack([v['x'][t:t+4] for v in [r,p,q]]))
        a=torch.tensor(np.stack([v['a'][t:t+3] for v in [r,p,q]]))
        phys=state_from_obs(x);target=phys[:1,1:].expand(3,-1,-1)
        y=phys[:,0];path=[]
        for i in range(3):y=kinematics(y,a[:,i]);path.append(y)
        force=torch.stack(path,1)
        fit=(force-phys[:,1:]).abs().amax((0,1))
        real=errors(phys[:,1:].double(),target.double())[0]
        sec=float((real[1]-real[2])/z['width'])
        first=torch.tensor(r['p'][t:t+1])
        v,l,e,act,tape=roll(pi,dyn,x[:1],None,'F',first)
        clock=pi.e(x[0])[:,-1]
        expect=(90-t-torch.arange(4))/90.
        clk=max(float(abs(clock-expect).max()),max(abs(float(q[0,-1])-float(expect[i+1])) for i,q in enumerate(tape)))
        actual_c=next(u for u in meta['records'] if u['m']==z['m'])
        ref_type='auto' if actual_c['idx']==r['idx'] else 'assisted'
        item=dict(k=k,slot=slot,m=z['m'],t=t,axis=j,role=z['role'],source=ref_type,P=z['P'],F=z['F'],D=z['D'],significant=z['significant'],
            predicted_J=z['pred'],pred_repeat=float(v),same_reference=float(real[0]),clock_error=clk,force_error=fit.tolist(),
            action_error=(torch.cat(act)-a[0]).abs().amax(0).tolist(),d_check=sec)
        if ref_type=='auto':
            assert not actual_c['y'] and float(real[0])==0
        rows.append(item)
 report=dict(k=k,clock=max((r['clock_error'] for r in rows),default=None),
     xyz=np.max([r['force_error'] for r in rows],axis=0).tolist() if rows else [],rows=rows)
 atom(J/f'proof/physics_{k}.json',report,True)
 for name in ('auto','assisted'):
    v=[r for r in rows if r['source']==name]
    if v:print(k,name,len(v),'clock',report['clock'],'max K',report['xyz'],'median abs D,P,F, J, action error',
        np.median([[abs(r[n]) for n in ('D','P','F','predicted_J')]+r['action_error'] for r in v],0))
if __name__=='__main__':
 for key in sys.argv[1:]:diagnose(int(key))
