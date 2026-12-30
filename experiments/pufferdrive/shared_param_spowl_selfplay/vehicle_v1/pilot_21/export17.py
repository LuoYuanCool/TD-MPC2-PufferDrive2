"""Apply the moving average to a copy and verify deterministic inference after reload."""
import numpy as np
import torch
from policy05 import path_for, GROUP, load_policy, policy_actions
from ema04 import live
from train02 import base

@torch.no_grad()
def export():
    base.enforce_strict_fp32(1,label="Pilot17 export")
    step = 350000
    raw = path_for(step)
    dest = path_for(step,'ema')
    ck = raw.parent
    assert (ck.parent/'logs/complete.json').is_file()
    state = torch.load(raw, map_location='cpu', mmap=True, weights_only=False)
    avg = torch.load(ck/'ema-00350000.pt', map_location='cpu', mmap=True, weights_only=False)
    assert avg['step']==step and avg['ema_count']==state['ema_count']==20000
    assert avg['start']==330000 and avg['half_life']==2000 and state['variant']=='raw'
    obs = torch.load(ck/'obs-00330000.pt', map_location='cpu',weights_only=True)
    agent,_,_ = load_policy(raw,GROUP,step)
    before = policy_actions(agent,obs,deterministic=True)
    params = live(agent.model)
    assert params.keys()==avg['shadow'].keys()
    for key,param in params.items():
        param.copy_(avg['shadow'][key])
        state['model'][key]=avg['shadow'][key]
    expected = policy_actions(agent,obs,deterministic=True)
    state.update(variant='ema',checkpoint_kind='inference_only',source_raw=str(raw),
                 resume_from=str(ck/'resume-00350000.pt'))
    if not dest.exists():
        base.atomic_torch_save(state,dest)
    loaded,_,_ = load_policy(dest,GROUP,step)
    actual = policy_actions(loaded,obs,deterministic=True)
    np.testing.assert_array_equal(actual,expected)
    assert np.isfinite(actual).all() and np.abs(actual).max()<=1
    report = dict(ema_count=avg['ema_count'],n_keys=len(params),obs=len(obs),
         changed_actions=int(np.any(before!=actual,axis=1).sum()),max_error=float(np.abs(actual-expected).max()))
    base.atomic_write_json(ck.parent/'logs/export.json',report)
    print('EMA',dest,report)

if __name__=='__main__':
    export()
