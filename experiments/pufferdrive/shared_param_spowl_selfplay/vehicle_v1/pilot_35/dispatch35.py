"""Read-only check on this run's C0. No training, guard modifications or evaluation."""
from loss35 import *
def aligned(model,values,alpha):
    if not alpha:return {}
    # Keep original dispatch of fused linear kernels. no_grad suppresses graph construction.
    def view(p):
        v=values[p] if alpha==1. else p.detach()+(values[p]-p.detach())*alpha
        return v.detach().requires_grad_(p.requires_grad)
    return {n:view(p) for n,p in model.named_parameters()}

def raw(model,values,alpha):
    if not alpha:return {}
    if alpha==1.:return {n:values[p] for n,p in model.named_parameters()}
    return {n:p.detach()+(values[p]-p.detach())*alpha for n,p in model.named_parameters()}

@torch.no_grad()
def run():
 base.enforce_strict_fp32(1,label='guard35')
 pi,orig=get_actor(0);pi=pi.cuda().eval()
 d=load(J/'packet/0.pt')
 x=torch.tensor(np.stack([p['real'][:,0] for p in d['fm'][:48]]),device='cuda')
 v={p:p.detach().clone()+1.e-4 for p in pi.parameters()}
 checked=[]
 for n in (8,16,32,48):
    for a,b in [(1.,1.),(.5,.0625),(.25,.0),(.0,1.)]:
        c=copy.deepcopy(pi)
        for m,ref,r in [(c.e,pi.e,a),(c.head,pi.head,b)]:
            for i,j in zip(m.parameters(),ref.parameters(),strict=True):
                i.copy_(v[j] if r==1. else j+(v[j]-j)*r)
        target=c(x[:n]);err=[]
        for mapping in (raw,aligned):
            z=pure(pi.e,mapping(pi.e,v,a),x[:n])
            y=pure(pi.head,mapping(pi.head,v,b),torch.cat([state_from_obs(x[:n]),z],-1))[...,:2]
            err.append(float((y-target).abs().max()))
        checked.append([n,a,b,*err])
 assert digest(pi)==orig
 print('tests',len(checked),'max before and after',max(c[3] for c in checked),max(c[4] for c in checked))
 atom(J/'tests/dispatch.json',dict(actor=orig,comparisons=checked),True)
if __name__=='__main__':run()
