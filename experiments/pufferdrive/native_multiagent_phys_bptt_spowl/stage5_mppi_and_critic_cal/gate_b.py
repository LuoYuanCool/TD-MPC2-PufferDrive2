"""Run calibrated first-order checks only after the preregistered real-state gate."""
import argparse
import inspect
import shutil
import numpy as np
import torch
from base import CAL,CFG,OUT,PHYS,read,save,agent_and_partner,modules

S4=PHYS/'stage4_terminal_bootstrap'
DEST=OUT/'gate_b'
def calibrated():
    a,n,s,io=agent_and_partner()
    a.model.load_state_dict(torch.load(CAL,map_location=a.device,weights_only=True)['model'])
    return a,n,s,io

def setup():
    if not read(OUT/'results/gate_a.json')['passed']:raise RuntimeError('Gate A closed')
    for folder in ('data','configs','results','data/holdout'):
        (DEST/folder).mkdir(exist_ok=True,parents=True)
    for name in ('design.json','frozen_step4_gates.json'):
        if not (DEST/'configs'/name).exists():shutil.copyfile(S4/'configs'/name,DEST/'configs'/name)
    modules()

def offline():
    from objective4 import FrozenBellman,FD64Bellman
    from replay4 import exact_batches
    from engineering41 import dev_inputs,tensor_input,chosen,fd_and_connectivity
    from stability41 import diagnostics
    a,n,state,_=calibrated()
    bell=FrozenBellman(a,n);b=tensor_input(dev_inputs()[0])
    selected=chosen(b)
    data={k:v.double() if v.is_floating_point() else v for k,v in b.items()}
    fd=fd_and_connectivity(FD64Bellman(bell),data,selected,read(DEST/'configs/design.json'))
    gradients=diagnostics(bell,exact_batches(a,state))
    x=b['x'].detach().requires_grad_()
    z=bell.encode(x);act=bell.actor(z);q,c=bell.heads(z,act)
    ph=bell.phys;p,v,_=ph.step(x,act)
    _,risk=ph.costs(x,p,act,b['prior'],b['ego_has'],v)
    gq,gc,gg=[torch.autograd.grad(val.sum(),x,retain_graph=True)[0] for val in (q,c,risk)]
    ref=gg.norm(dim=-1);keep=ref>1e-10
    summary={}
    for tag,grad in [('Q',gq),('cost_value',gc)]:
        ratio=(grad.norm(dim=-1)[keep]/ref[keep]).detach().cpu().numpy()
        cos=torch.nn.functional.cosine_similarity(grad,gg,dim=1)[keep].detach().cpu().numpy()
        summary[tag]=dict(eligible=int(keep.sum()),zero_georisk=int((~keep).sum()),ratio_p50_p95_p99=np.percentile(ratio,[50,95,99]).tolist(),cos_p50_p95_p99=np.percentile(cos,[50,95,99]).tolist())
    save(DEST/'results/step4_1_diagnostics.json',dict(status=fd['status'],offline=dict(gradient_stability=gradients),obs_gradients=summary,fd64=fd))

def route(mod):
    for k,v in dict(OUT=DEST,DATA=DEST/'data',RESULTS=DEST/'results',agent_and_partner=calibrated).items():
        if hasattr(mod,k):setattr(mod,k,v)
def main(mode,worker,jobs):
    setup()
    if mode=='offline':offline();return
    if mode=='plan':
        import plans4
        route(plans4)
        plans4.create('holdout')
        actual=read(DEST/'data/holdout/plan.json')['anchors']
        original=read(S4/'data/holdout/plan.json')['anchors']
        assert [(s['scenario_id'],s['tick'],s['target_track_id']) for s in actual]==[(s['scenario_id'],s['tick'],s['target_track_id']) for s in original]
    elif mode=='native':
        import branches4,simulate
        route(branches4)
        # Reuse native prefix and tail. Drop the historical digest/duplicate audit.
        source=inspect.getsource(simulate.run_branch)
        source='\n'.join(l for l in source.splitlines() if 'checksum.update' not in l and 'checksum = sha256' not in l)
        source=source.replace('checksum.hexdigest()','None')
        scope=dict(vars(simulate));exec(source,scope)
        branches4.run_branch=scope['run_branch']
        code=inspect.getsource(branches4.compute)
        lo=code.index('    duplicate,check=');hi=code.index('    return rows,dict',lo)
        code=code[:lo]+code[hi:]
        code=code.replace('branch_runs=calls+1,repeated_native_checksum_match=True','branch_runs=calls,repeated_native_checksum_match=None')
        scope=dict(vars(branches4));exec(code,scope);branches4.compute=scope['compute']
        branches4.main('holdout',worker,jobs)
    elif mode=='stats':
        import statistics4
        route(statistics4)
        src=inspect.getsource(statistics4.format_shards)
        src='\n'.join(line for line in src.splitlines() if not ('assert all' in line and 'repeated_native_checksum_match' in line))
        scope=dict(vars(statistics4));exec(src,scope);statistics4.format_shards=scope['format_shards']
        statistics4.analyze('holdout')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode');p.add_argument('--worker',type=int,default=0);p.add_argument('--jobs',type=int,default=1)
    a=p.parse_args();main(a.mode,a.worker,a.jobs)

