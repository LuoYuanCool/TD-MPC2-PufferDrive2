"""Numerical termination/censoring contract and category counts on the frozen draws."""
from collections import Counter
import torch
from setup4 import RESULTS,read,save,agent_and_partner
from objective4 import FrozenBellman
from replay4 import exact_batches


def synthetic(bell):
    device=bell.agent.device
    dist=[1.75,2.25,3.25,6.,7.]
    x=torch.zeros((len(dist),1121),device=device)
    x[:,0]=torch.tensor(dist,device=device)*.005
    x[:,2]=.05
    x[:,3]=.12
    x[:,4]=.15
    hist=torch.zeros((5,31,4),device=device)
    has=torch.zeros((5,31),device=device,dtype=torch.bool)
    rem=torch.tensor([3,3,3,2,3],device=device)
    outcome={}
    for m in ("P0","P1"):
        act=torch.zeros((5,3,2),device=device,requires_grad=True)
        path=bell.roll(m,x,3,actions=act,hist=hist,has=has,remaining=rem)
        wanted=[[0,0,0,0],[1,0,0,0],[1,1,1,0],[1,1,1,1],[1,1,1,1]]
        assert path.alive.int().tolist()==wanted
        assert path.complete.tolist()==[False,False,True,False,True]
        br=bell.bellman(path)
        assert torch.count_nonzero(br["tr"][:3])==0 and torch.count_nonzero(br["tc"][:3])==0
        for k,val in enumerate(("tr","tc")):
            g=torch.autograd.grad(br[val].sum(),act,retain_graph=k==0)[0]
            assert torch.count_nonzero(g[:3])==0
        with torch.no_grad():
            r,c=bell.immediate(path.z[:,:-1],path.action[:,:-1])
            q,qc=bell.heads(path.z[:,-1],path.action[:,-1])
            J=q*path.alive[:,-1]
            remaining=qc*path.alive[:,-1]
            window=remaining
            for k in (2,1,0):
                J=r[:,k]*path.alive[:,k]+bell.gr*J
                remaining=c[:,k]*path.alive[:,k]+bell.gc*remaining
                window=window+remaining
            assert torch.allclose(J,br["r"]+br["tr"],atol=2e-6,rtol=0)
            assert torch.allclose(remaining,br["c"]+br["tc"],atol=2e-6,rtol=0)
            assert torch.allclose(window/4,br["bar0"]+br["barT"],atol=2e-6,rtol=0)
        outcome[m]=dict(synthetic_cases=["inactive","early_goal","goal_at_H","timeout_before_H","ordinary"],
                        masks=wanted,complete=path.complete.tolist(),masked_terminal_gradients_zero=True,recursive_bellman_match=True)
    return outcome


@torch.no_grad()
def count(bell,source):
    batches,hist,has,replay=source
    c={m:Counter() for m in ("P0","P1")}
    for i in range(32):
        x,*_=batches.sample()
        for model in c:
            b=bell.roll(model,x[0],3,hist=torch.as_tensor(hist[i],device="cuda"),has=torch.as_tensor(has[i],device="cuda"))
            start=b.alive[:,0]
            z=c[model]
            z["inactive_initial"]+=int((~start).sum())
            z["goal_before_H"]+=int((start&~b.alive[:,2]).sum())
            z["goal_at_H"]+=int((b.complete&~b.alive[:,3]).sum())
            z["ordinary_H_complete"]+=int((b.complete&b.alive[:,3]).sum())
    for model,r in c.items():
        r["actual_timeout_before_H"]=0
        assert sum(r.values())==8192
        r["total"]=8192
    return c


def main():
    agent,net,state,_=agent_and_partner()
    bell=FrozenBellman(agent,net)
    s=synthetic(bell)
    f=count(bell,exact_batches(agent,state))
    base=read(RESULTS/"step4_1_diagnostics.json")
    for model in f:
        r=f[model]
        frac=(r["goal_at_H"]+r["ordinary_H_complete"])/8192
        assert frac==base["offline"]["gradient_stability"]["groups"]["A" if model=="P0" else "B"]["complete_window_fraction"]
    save(RESULTS/"step4_1_mask_contract.json",dict(status="PASS",synthetic=s,exact_replay_partition=f))
    print(f"Terminal/censoring contract verified; Replay categories {f}.")


if __name__=="__main__":
    main()
