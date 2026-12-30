from train import base,restore_agent,create_agent
from extra19 import *
base.enforce_strict_fp32(1,label='probe19')
ck=torch.load(root/'B1/pilot_01/common/checkpoints/resume-00010000.pt',weights_only=False,mmap=True,map_location='cpu')
assert ck['gradient_updates']==10000
rows=[r for r in load(root/'branches/shared/10000.pt')['rows'] if r['T'].max()>3]
test=[r for r in load(root/'heldout/B1/10000.pt')['rows'] if r['T'].max()>3]
out={}
updates=[]
for mode in ('C0','C1'):
    ag,_,_=create_agent(ck['native_layout'],ck['spec']['method'],seed=1,compile_flag=False)
    learner=restore_agent(ag,ck['spec'],ck)
    ag.model.eval()
    ps=list(ag.model.task_values.parameters())
    @torch.no_grad()
    def score():
        ce,f,s,meta=branch_loss(ag,test)
        return dict(**meta,ce=float(ce),flip=float(f),same=float(s))
    start=vector(ps)
    out[mode]=dict(before=score(),train=[])
    for i in range(0,len(rows),16):
        ce,f,s,meta=branch_loss(ag,rows[i:i+16])
        g=torch.autograd.grad(f+s,ps,retain_graph=True)
        ag.optim.zero_grad(set_to_none=True)
        loss=.1*ag.cfg.value_coef*(ce+(f+s if mode=='C1' else 0))
        loss.backward()
        assert all(p.grad is None for p in ag.model.parameters() if all(p is not x for x in ps))
        a=torch.nn.utils.clip_grad_norm_(ps,ag.cfg.grad_clip_norm,error_if_nonfinite=True)
        ag.optim.step()
        out[mode]['train'].append(dict(**meta,ce=float(ce.detach()),flip=float(f.detach()),same=float(s.detach()),norm=float(a),gdelta=float(norm(g))))
    updates.append(vector(ps)-start)
    out[mode].update(after=score(),displacement=float(updates[-1].norm()))
    del learner,ag
assert out['C0']['before']==out['C1']['before']
out['gap']=float((updates[1]-updates[0]).norm())
if any(r['gdelta'] for r in out['C1']['train']):assert out['gap']>0
print(out['gap'],out['C1']['after'])
(root/'logs/probe.json').write_text(json.dumps(out,indent=2,allow_nan=False))
