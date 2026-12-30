"""Read-only independent post-submit FP32 control check on stored observations. Never touches the simulator step."""
import engine27 as service
from common27 import *
def ctrl(path,x):
 service.install(path)
 z=torch.cat([service.mu(service.s.encode(a),service.s.m) for a in x.split(32)])
 return z
def diff(pred,post):
 u=pred.tanh();v=post.tanh();d=v-u
 return float(d.square().mean().sqrt()),int(d.ne(0).any(dim=-1).sum())
def verify(k,r):
 f=J/k/f'{r:03}';parent=J/k/f'{r-1:03}'/'actor.pt';dst=f/'actor.pt'
 q=rd(f/'round.json');state=get(f/'state.pt');p=get(parent);b=get(dst)
 assert state['next_round']==r+1 and state['sha']==digest(b['model'])==q['version'] and q['parent']==digest(p['model'])
 assert torch.isfinite(state['moment']).all() and state['moment'].shape[0]==2 and q['freeze']==rd(J/k/'code.json')['freeze']
 assert set(state['hist'])==pool and all(u>r for u in state['queue']) and set(state['res'])<=pool
 for a in state['res'].values():assert not np.any(a['c'][a['T']:])
 for name in ('_encoder.state.half_range','_pi.2.bias','_pi.2.weight'):
    sel=slice(None) if name.startswith('_encoder') else slice(2,None)
    assert torch.equal(p['model'][name][sel],b['model'][name][sel])
 with np.load(f/'trajectories.npz') as z:
    t=z['T'][:128];end=t.sum();x=torch.from_numpy(z['x'][:end]);logged=torch.from_numpy(z['mu'][:end])
 assert x.shape==(end,1126)
 x=torch.cat((x,x.new_zeros((-end%32,1126))))
 before=ctrl(parent,x)[:end]
 assert torch.equal(before,logged),(k,r,(before-logged).abs().max().item())
 after=ctrl(dst,x)[:end]
 v,changed=diff(before,after)
 initial=np.r_[0,t.cumsum()[:-1]]
 rms0,changed0=diff(before[initial],after[initial])
 sel=q['selected']['pick'];cand=q['candidates'][sel]
 assert (changed>0)==(sel!='origin')
 length=[]
 for pref in ['_encoder.','_pi.']:
    dd=torch.cat([(b['model'][key]-val).flatten().double() for key,val in p['model'].items() if key.startswith(pref)])
    length.append(float(dd.norm()))
 assert np.allclose(cand.get('actual',[0.,0.]),length,rtol=5e-5,atol=1e-11)
 zeros=[i for i,a in enumerate(q['info']) if a['F'] and not a['mg']]
 n_sat=0
 for i in zeros:
    roots=[initial[i]+t for j,t in q['world']['indices'] if j==i]
    if (before[roots].tanh().abs()==1.).all():n_sat+=1
 return dict(arm=k,r=r,label=sel,dEc=length[0],dPi=length[1],cpu_rms=v,all_frames=end,changed=changed,
    rms_gpu=cand['rms'],first_changed=changed0,first_rms=rms0,zero_M=len(zeros),both_saturated=n_sat,
    long_exact=float((before[:,0].tanh().abs()==1.).float().mean()),turn_exact=float((before[:,1].tanh().abs()==1.).float().mean()),
    mean_error=float((before-logged).abs().max()),pending=sum(map(len,state['queue'].values())),digest=q['version'])
@torch.inference_mode()
def run(n):
 service.setup()
 fp=J/'proof/deployment.csv'
 fp.parent.mkdir(exist_ok=True)
 start=time.time()
 current=read(fp) if fp.is_file() else []
 done={(x['arm'],int(x['r'])) for x in current}
 assert all(rd(J/x['arm']/f"{int(x['r']):03}"/'done.json')['version']==x['digest'] for x in current)
 for arm in 'AB':
    for r in range(1,n+1):
        if (arm,r) in done:continue
        row=verify(arm,r);current.append(row)
        if r%8==0 or r==n:
            table(fp,current)
            print(arm,r,row['label'],row['cpu_rms'],row['dEc'],row['dPi'],time.time()-start)
if __name__=='__main__':run(int(sys.argv[1]))
