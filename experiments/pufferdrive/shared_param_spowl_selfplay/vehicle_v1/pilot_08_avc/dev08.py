"""Compare three-step choice ordering and matched hand-backs on training-internal maps."""
import csv, json, sys
from pathlib import Path
import numpy as np
import torch
import sim08
from sim08 import DATA, ROOT, eval06
from objective08 import values,teacher_pi,targets
from C_v11.readout import load_for_eval

@torch.no_grad()
def dev(step,g):
    if g=='parent':
        model=sim08.ag
        path=eval06.P05/'R0-LR/checkpoints/inference-ema-00350000.pt'
        saved=torch.load(path,mmap=True,weights_only=False,map_location='cpu')
    else:
        folder=ROOT.parent/'pilot_06_risk/G0' if g=='A' else ROOT/g
        path=folder/'checkpoints'/f'inference-ema-{step:08d}.pt'
        model,_,saved=eval06.load(path,'G0' if g=='A' else g,'ema',step)
    out=ROOT/'dev'/g/str(step)
    out.mkdir(parents=True,exist_ok=True)
    read=load_for_eval(saved['readout'],model.device)
    pi=teacher_pi(model)
    with np.load(DATA/'dev.npz') as f:
        idx=f['h']==3
        mid=f['mid'][idx]
        meta=f['meta']
        x,a,ref,y,r=[torch.as_tensor(f[k][idx],device=model.device) for k in ('x','plan','actor','y','yr')]
    rows=[]
    for j in range(0,len(x),512):
        u=slice(j,j+512)
        left,right=values(model,read,pi,x[u],a[u],ref[u])
        rows.append(left-right)
    pred=torch.cat(rows).cpu().numpy()
    label=targets(y,r).cpu().numpy()
    summary={'group':g,'step':step}
    for i,name in enumerate(['goal','risk']):
        change=label[:,i]!=0
        hit=np.sign(pred[:,i])*label[:,i]
        acc=.5*(1+hit)
        per_map=[acc[(mid==m)&change].mean() for m in np.unique(mid[change])]
        summary[name]={'maps':len(per_map),'pairs':int(change.sum()),'map_acc':float(np.mean(per_map)),
                       'diff_mse':float(np.mean((pred[:,i]-label[:,i])**2))}
    np.savez(out/'paired.npz',mid=mid,pred=pred,label=label)
    # Interventions that safely arrive after 6 steps but failed after 3 on the frozen reference.
    t0={m:t for m,t,*_ in meta}
    t=np.array([t0[m] for m in mid])
    tick=np.rint(90*(1-x[:,-2].cpu().numpy())).astype(int)
    use=(tick==t+3)&(label[:,0]==1)
    plan=a.cpu().numpy()[use]
    mids=mid[use]
    length=tick[use]
    tapes={}
    for b in range(8):
        with np.load(DATA/f'base{b:03d}.npz') as f:
            tapes.update(zip(f['mid'],f['act']))
    forced=np.stack([tapes[m] for m in mids])
    for k,end in enumerate(length):
        forced[k,end-3:end]=plan[k]
    sim08.ag=model
    obs,_,ev,ends=sim08.run(mids,(forced,length))
    np.testing.assert_allclose(obs[np.arange(len(mids)),length],x.cpu().numpy()[use],atol=1e-5,rtol=0)
    summary['handback']={'maps':len(np.unique(mids)),'n':len(mids),'outcomes':np.bincount(ev,minlength=4).tolist()}
    with (out/'handback.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['map_id','tick','long','steer','outcome','end'])
        w.writerows(zip(mids,length,*plan.T,ev,ends))
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    print(summary)
if __name__=='__main__':
    step=int(sys.argv[1])
    for g in sys.argv[2:]:dev(step,g)
