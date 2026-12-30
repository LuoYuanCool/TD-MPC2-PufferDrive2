"""I909 only, post-primary mechanism check. No validation access or model selection."""
from train15 import *
from sim15 import simulate, read, write, save as save_trace

folder=OUT/'I909'
dest=folder/'keep'
dest.mkdir(exist_ok=True)
torch.use_deterministic_algorithms(True)
ck=get(I/'I909/actor.pt')
ag=get_model('I909')
model=ag.model.requires_grad_(False)
plan,z,a,ref,target=prepare(folder,909,model,get(I/'data/cache.pt'))
with np.load(folder/'plan.npz') as data:
    for key,v in plan.items():np.testing.assert_array_equal(data[key],v)
assert (folder/'E.pt').is_file()
if sys.argv[1]=='train':
    assert not (dest/'detached.pt').exists()
    w,opt=restore(ck)
    weight=torch.from_numpy(plan['D']).cuda()
    progress=[]
    steps=[]
    start=monotonic()
    for step,(i,j) in enumerate(zip(plan['segment'],plan['anchor']),1):
        i,j=torch.from_numpy(i).cuda(),torch.from_numpy(j).cuda()
        opt.zero_grad(set_to_none=True)
        d,b=losses(w,z[i],a[i],weight[i],ref[j],target[j])
        loss=(d+32*b.detach())/33
        if step==1:
            old=next(q for q in read(folder/'steps.csv') if q['arm']=='D')
            assert float(old['loss'])==float(loss.detach())
        before=vec(w.values()).detach()
        loss.backward()
        norm=clip_grad_norm_(list(w.values()),1.,error_if_nonfinite=True)
        opt.step()
        change=(vec(w.values()).detach()-before).norm()
        steps.append(dict(step=step,demo=d.item(),keep=b.item(),loss=loss.item(),norm=norm.item(),adam=change.item()))
        if step in (32,64,128,256):
            pred=fit(w,z,a,plan,'detached',step,progress)
    save(dest/'detached.pt',dict(head={k:u.detach().cpu() for k,u in w.items()},optim=opt.state_dict(),step=2816,seed=909,parent_id=ck['parent_id']))
    table(dest/'fit.csv',progress)
    table(dest/'steps.csv',steps)
    np.save(dest/'pred.npy',pred)
    print('detached fit seconds',monotonic()-start,'GPU bytes',torch.cuda.max_memory_allocated(),progress[-8:])
else:
    arm=sys.argv[1]
    assert arm in ['D','detached']
    state=get(folder/'D.pt' if arm=='D' else dest/'detached.pt')
    model._pi.load_state_dict({k[4:]:v for k,v in state['head'].items()})
    rows=read(OUT/'base/I909.csv')
    tr=simulate(rows,{1:ag},dest,arm,1)
    sel=set(plan['mid'])
    write(dest/(arm+'.csv'),[dict(r,chosen=int(int(r['map_id']) in sel),new_y=y,new_end=e) for r,y,e in zip(rows,tr['y'],tr['end'])])
    save_trace(dest/(arm+'.npz'),tr)
