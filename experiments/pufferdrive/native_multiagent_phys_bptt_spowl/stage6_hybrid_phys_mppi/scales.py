"""Paired c_n(o_t,a_t) and instantaneous risk at the true outgoing o_{t+1}."""
import numpy as np
import torch
from study import *
from base import load_models
from hybrid import risks
from common import math
import inspect,textwrap
from phys_world_model import PhysWorldModel

@torch.no_grad()
def main():
    assert (OUT/'confirm_512_manifest.json').exists()
    ag,_=load_models(False)
    src=textwrap.dedent(inspect.getsource(PhysWorldModel.costs))
    src=src[:src.index('    geo =')]+ '    return present_car_risk,edge_risk\n'
    gl=dict(PhysWorldModel.costs.__globals__);exec(src,gl)
    path=sorted((PRE/'data/onpolicy/val_det').glob('*.npz'))[0]
    with np.load(path) as d:
        obs,act,length=d['obs'],d['action'],d['length']
        i,t=np.where(np.arange(act.shape[1])[None,:]<length[:,None])
        data=[]; max_decode_error=0.0; native_shape=None
        for start in range(0,len(i),128):
            ids,ticks=i[start:start+128],t[start:start+128]
            x,y,a=[torch.tensor(v,device=ag.device) for v in (obs[ids,ticks],obs[ids,ticks+1],act[ids,ticks])]
            z=ag.model.encode(x,None)
            logits=ag.predictions(z,a,'cost_heads')
            assert logits.shape==(5,len(x),101)
            cn=ag.cost_values(z,a,'cost_heads').squeeze(-1)
            decoded=math.two_hot_inv(logits,ag.cfg).mean(0).squeeze(-1)
            error=float((decoded-cn).abs().max());assert error<1e-6
            max_decode_error=max(max_decode_error,error);native_shape=list(logits.shape)
            rv,re=risks(ag.physical,y)
            orig=gl['costs'](ag.physical,x,y,a,a,torch.zeros_like(cn,dtype=torch.bool),torch.zeros_like(a))
            assert torch.allclose(orig[0],rv,atol=2e-6,rtol=2e-5) and torch.equal(orig[1],re)
            data.append(torch.stack((cn,rv,re),1).cpu().numpy())
        arr=np.concatenate(data)
        out=dict(source=str(path),episodes=len(length),transitions=len(i),timing='pre-action neural expected native event cost vs same transition post-action 0-second SAT and post-action distance to edge, including original outgoing observation at episode end; no TTC horizon',scales={k:dict(mean=float(s.mean()),p50=float(np.median(s)),p90=float(np.percentile(s,90)),p99=float(np.percentile(s,99)),unit=u) for k,s,u in zip(('c_n','r_v','r_e'),arr.T,('expected binary event cost','geometric proximity proxy','geometric proximity proxy'))})
        out['cost_decoder']=dict(example_logits_shape=native_shape,bins=ag.cfg.num_bins,ensemble_heads=ag.safe['num_c'],vmin=ag.cfg.vmin,vmax=ag.cfg.vmax,order='softmax per head over 101 bins, expected symlog bin, symexp per head, then arithmetic mean over five decoded scalars',max_abs_difference_from_native=max_decode_error,ap='eligible_elites compares imagined reward/cost to valid priors; no cost_limit threshold in AP',adm='original action_gate compares neural Q/Cost Value of proposed action to neural policy bootstrap interval; neural values never replaced')
        write(OUT/'results/alignment_scales.json',out)
        print(out)
if __name__=='__main__':main()

