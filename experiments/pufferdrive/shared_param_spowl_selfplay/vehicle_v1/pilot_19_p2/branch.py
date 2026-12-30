import torch,numpy as np,json,sys,time
from locate import root,find
import collect17 as sim
from cohorts17 import write,digest
def local(ids,head,entry,change):
    # Feedback on the branch's own current states, with common displacement for each map.
    origin=sim.pi
    time=[0]
    def perturb(z,w):
        a=origin(z,w)
        j=time[0];time[0]+=1
        if entry<=j<entry+3:
            # direction is common to this batch, remains aligned even as the active set changes
            return (a+change).clamp(-1,1)
        return a
    sim.pi=perturb
    try:res=sim.drive(ids,head,record=True)
    finally:sim.pi=origin
    assert time[0]==int(res['end'].max())
    return res
@torch.no_grad()
def collect(arm,k,diag):
    start=time.perf_counter()
    path=find(arm,k)
    out=root/('heldout' if diag else 'branches')/(arm if diag or k!=10000 else 'shared')
    out.mkdir(parents=True,exist_ok=True)
    path_out=out/f'{k}.pt'
    if path_out.exists():
        assert sim.get(path_out)['sha']==digest(path)
        return
    split=json.loads((root/'split.json').read_text())
    ids=split['diagnostic'] if diag else split['branches'][str(k)]
    ck=sim.get(path)
    assert ck['gradient_updates']==k
    env=sim.environment([sim.roster[ids[0]]],sim.TROOT)
    try:w=sim.install(ck['model'],env.envs[0])
    finally:env.close()
    rng=np.random.default_rng(191212 if diag else 191300+k)
    table=[];rows=[];steps=0;missing=0
    for i,part in enumerate(np.array_split(ids,16)):
        t=12*(i//8)
        angle=i%8*np.pi/4
        d=.18*torch.tensor([[np.cos(angle),np.sin(angle)]],dtype=torch.float32)
        n=len(part)
        a=rng.uniform(-1,1,(n,2)).astype('f')
        b=sim.drive(part,w,record=True)
        near=local(part,w,t,d)
        rand=sim.drive(part,w,forced=(np.repeat(a[:,None],90,axis=1),np.full(n,t),np.full(n,t+3)),record=True)
        data=[b,near,rand]
        steps+=sum(int(u['end'].sum()) for u in data)
        for j,mid in enumerate(part.tolist()):
            m=sim.roster[mid]
            keys=dict(mid=mid,track=int(m['track_id']),scenario=m['scenario_id'],t=t,direction=i%8,ax=float(a[j,0]),ay=float(a[j,1]))
            T=torch.tensor([int(u['end'][j])-t for u in data])
            y=torch.tensor([int(u['y'][j]) for u in data])
            for u in data[1:]:
                np.testing.assert_array_equal(u['x'][j,:t+1],b['x'][j,:t+1])
                np.testing.assert_array_equal(u['a'][j,:t],b['a'][j,:t])
            hit=int(T[0]<=0)
            if hit:
                assert (T==T[0]).all() and (y==y[0]).all()
                missing+=1
            else:
                assert (T>0).all()
                aa=torch.from_numpy(np.stack([u['a'][j,t:t+4] for u in data]))
                assert aa.abs().max()<=1
                r=torch.from_numpy(np.stack([u['x'][j,t+3] for u in data]))
                x=torch.from_numpy(b['x'][j,t].copy())
                assert abs(float(x[-2])*90-(90-t))<1e-4
                rows.append(dict(**keys,x=x,r=r,a=aa,T=T,y=y))
            for l,u in enumerate(data):
                table.append(dict(**keys,missing=hit,branch=l,y=int(y[l]),end=int(T[l])+t,
                    **{f'a{j1}_{j2}':float(v) for j1,act in enumerate(u['a'][j,t:t+4]) for j2,v in enumerate(act)}))
    info=dict(arm=arm,k=k,diag=diag,sha=digest(path),steps=steps,missing=missing,maps=len(ids),runs=len(ids)*3,seconds=time.perf_counter()-start)
    write(out/f'{k}.csv',table)
    sim.dump(out/f'{k}.json',info)
    sim.save(path_out,dict(rows=rows,**info))
    print('BRANCH',info)
if __name__=='__main__':
    sim.enforce_strict_fp32(sim.EVAL_SEED,label='branch19')
    sim.device='cpu'
    torch.set_num_threads(1)
    collect(sys.argv[1],int(sys.argv[2]),len(sys.argv)>3)
