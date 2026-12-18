"""Materialize standard-format EMA inference weights and verify the policy at every step."""
import numpy as np
import torch
from common_sp import EVAL_SEED, enforce_strict_fp32, atomic_write_json
from policy05 import ROOT,GROUP,START,STEPS,path_for,load_policy
from self05 import evaluator,prior
from train02 import base
from ema04 import live


def export(step):
    path=path_for(step)
    agent,_,_=load_policy(path)
    baseline=prior.probe_actions(agent,GROUP)
    stats=prior.apply_shadow(agent,GROUP,step)
    expected=prior.probe_actions(agent,GROUP)
    dest=path_for(step,'ema')
    if not dest.exists():
        source=prior.read(path)
        assert source['variant']=='raw' and source['ema_count']==step-START
        for name,param in live(agent.model).items():
            assert name in source['model'] and param.shape==source['model'][name].shape
            source['model'][name]=param.detach().cpu().clone()
        resume=path.with_name(f'resume-{step:08d}.pt')
        source.update(variant='ema',checkpoint_kind='inference_only',source_raw=str(path),
                      resume_from=str(resume) if resume.exists() else None)
        base.atomic_torch_save(source,dest)
    loaded,_,counts=load_policy(dest,GROUP,step)
    assert counts['actor_updates']==step
    original=live(agent.model)
    exported=live(loaded.model)
    assert exported.keys()==original.keys() and all(torch.equal(p,original[k]) for k,p in exported.items())
    actual=prior.probe_actions(loaded,GROUP)
    np.testing.assert_array_equal(actual,expected)
    return dict(group=GROUP,step=step,raw=str(path),ema=str(dest),
                action_max_error=float(np.abs(actual-expected).max()),obs_count=len(expected),
                changed_raw_actions=int(np.any(baseline!=actual,axis=-1).sum()),**stats)


if __name__=='__main__':
    enforce_strict_fp32(EVAL_SEED,label='pilot05/export')
    with evaluator():
        records=[export(step) for step in STEPS if step>START]
    atomic_write_json(ROOT/'tables/exports.json',records)
    for r in records:
        print('Exported',r['ema'],'max action deviation',r['action_max_error'])
