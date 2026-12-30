"""Score fixed real training references after learning. No actions are executed or selected here."""
from formal18 import OUT, C, get, digest, sim, table, dump, read, torch, np, ROOT, PILOT10, HIST, BASE
from guard18 import panel, NAMES, METRICS
from traj17 import errors
from pilot_09_policy_keep.core09 import pi

@torch.no_grad()
def report():
    torch.set_num_threads(1)
    bank=get(OUT/'base/bank.pt')
    shared=get(C/'data0.pt')
    raw=[]
    guard=[]
    first=panel(bank,[shared])
    def diag(arm,b,z,refs,tag):
        d,w,ns,groups=refs
        a=pi(d['z'],z)
        p,v,h=errors(a.view(-1,6,2),w)
        angle=torch.atan2(h.sin(),h.cos()).abs()
        y=(a-d['a']).view(-1,6,2)
        start=0
        for label,n in zip(NAMES,ns):
            ix=slice(start,start+n)
            start+=n
            if tag=='cumulative' and label!='new':continue
            u,s=y[ix].flatten(0,1).T
            raw.append(dict(arm=arm,step=256*(b+1),group=label,bank=tag,n=n,mean_u=u.mean().item(),B_delta=s.mean().item(),
                            mae_u=u.abs().mean().item(),mae_s=s.abs().mean().item(),p95_u=float(u.abs().quantile(.95)),
                            p95_s=float(s.abs().quantile(.95)),p6=p[ix,-1].mean().item(),v6=v[ix,-1].abs().mean().item(),
                            yaw6_deg=angle[ix,-1].rad2deg().mean().item()))
    for arm in 'ABCD':
        folder=OUT/arm
        parts=[shared]
        diag(arm,0,get(C/'warm.pt')['head'],first,'fixed')
        for b in range(1,10):
            if b>1:parts.append(get(folder/f'data{b-1}.pt'))
            ck=get(folder/f'round{b}.pt')
            z=ck['head']
            diag(arm,b,z,first,'fixed')
            diag(arm,b,z,panel(bank,parts),'cumulative')
            if arm in 'CD':
                moves=get(folder/f'moves{b}.pt')
                assert moves.shape==(256,4,5,6)
                before,raw_step,cap,actual=moves.unbind(1)
                assert (actual<=cap).all() and torch.equal(actual[:-1],before[1:])
                for i,g in enumerate(NAMES):
                    for j,k in enumerate(METRICS):
                        guard.append(dict(arm=arm,block=b,group=g,metric=k,violations=int((raw_step[:,i,j]>cap[:,i,j]).sum()),
                            initial=before[0,i,j].item(),peak=actual[:,i,j].max().item(),end=actual[-1,i,j].item(),
                            max_raw_over=(raw_step[:,i,j]-cap[:,i,j]).max().item(),max_actual_over=(actual[:,i,j]-cap[:,i,j]).max().item()))
    table(OUT/'motion.csv',raw)
    table(OUT/'limits_check.csv',guard)
    # Frozen, offline historical validation. No optimizer or sample passes back to the runs.
    def verify(v,w):
        a=get(v)
        b=get(w)
        key='model' if 'model' in a else 'head'
        norms=[float((x.double()-b[key][k].double()).abs().max()) for k,x in a[key].items() if torch.is_tensor(x)]
        return dict(tensors=len(norms),identical=norms.count(0.),max_delta=max(norms))
    comp={'ema':verify(ROOT/BASE,ROOT.parent/BASE),
          'warm':verify(C/'warm.pt',HIST/'correction/warm.pt'),
          'C_D_1':verify(OUT/'C/round1.pt',OUT/'D/round1.pt')}
    for j in range(1,10):
        ref=PILOT10/(f'G909/round{j}.pt' if j<4 else f'I909/round{j-3}.pt')
        comp['A'+str(j)]=verify(OUT/f'A/round{j}.pt',ref)
    dump(OUT/'comparison.json',comp)
    print('behavior and historical check',comp,flush=True)

if __name__=='__main__':report()
