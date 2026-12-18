"""Load an R0 or R0-LR default Actor in an already activated vehicle runtime."""
from pathlib import Path
from dataclasses import replace
import numpy as np
import torch
from pilot_model import create_agent, policy_actions

ROOT=Path(__file__).resolve().parent
GROUP='R0-LR'
EXPERIMENT='vehicle_v1/pilot_05_ego'
START=330000
STEPS=(START,340000,345000,350000)
PREFIX=('_encoder.state.', '_pi.')


def path_for(step, variant='raw'):
    if step==START:
        assert variant=='raw'
        return ROOT.parent/'pilot_03_actor/R0/checkpoints/step-00330000.pt'
    assert step in STEPS and variant in ('raw','ema')
    stem='step' if variant=='raw' else 'inference-ema'
    return ROOT/GROUP/'checkpoints'/f'{stem}-{step:08d}.pt'


def load_policy(path,group=None,step=None):
    saved=torch.load(path, map_location='cpu', weights_only=False, mmap=True)
    spec=saved['spec']
    checkpoint=saved['gradient_updates']
    if step is not None:
        assert step==checkpoint
    assert checkpoint in STEPS
    source=('vehicle_v1/pilot_03_actor','R0') if checkpoint==START else (EXPERIMENT,GROUP)
    assert (saved['experiment'],saved['group'])==(spec['experiment'],spec['group'])==source
    assert group is None or group==source[1] or (checkpoint==START and group==GROUP)
    assert (saved['route'],spec['seed'],spec['method'])==('Global',1,'D')
    if checkpoint!=START:
        assert spec['actor_lr']==1e-4 and saved['ema_count']==checkpoint-START
    counts=dict(gradient_updates=checkpoint,readout_updates=saved['readout']['updates'])
    assert counts['readout_updates']==saved['readout_updates']==checkpoint
    ag,cfg,_=create_agent(saved['native_layout'],'D',seed=1,compile_flag=False)
    ag.cfg=cfg=replace(cfg,work_dir=str(ROOT),drive_output=str(ROOT))
    ag.load(saved)
    ag.scale.load_state_dict(saved['scale'])
    ag.model.eval()
    counts['actor_updates']=int(ag.model.actor_update_count)
    assert counts['actor_updates']==checkpoint
    assert ag.branch=='I' and ag.factor and ag.constrain_p and ag.mode=='fixed_length'
    assert np.isclose(float(ag.discount),.95) and np.isclose(float(ag.cost_discount),.997)
    assert ag.scale.value.item()>0
    for name,p in ag.model.state_dict().items():
        if name.startswith(PREFIX):
            assert torch.equal(p.detach().cpu(), saved['model'][name]), name
    return ag,cfg,counts
