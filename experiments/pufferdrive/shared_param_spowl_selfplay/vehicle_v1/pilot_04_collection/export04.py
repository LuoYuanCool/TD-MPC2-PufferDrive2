"""Materialize the two averaged inference checkpoints. Never edit raw or resume artifacts."""
import json
from pathlib import Path

import numpy as np
import torch
from eval04 import ROOT, load_policy, probe_actions, apply_shadow, read, path_for, enforce_strict_fp32, EVAL_SEED
from common_sp import atomic_write_json
from train02 import base
from ema04 import live


def export(group):
    step=350000
    path=path_for(group,step,'step')
    agent,_,_=load_policy(path)
    raw_actions=probe_actions(agent,group)
    stats=apply_shadow(agent,group,step)
    golden=probe_actions(agent,group)
    source=read(path)
    dest=path.with_name('inference-ema-00350000.pt')
    if not dest.exists():
        # Preserve the raw file layout and all fixed buffers required by the normal loader.
        for name,param in live(agent.model).items():
            assert name in source['model'] and param.shape==source['model'][name].shape
            source['model'][name]=param.detach().cpu().clone()
        source.update(variant='ema',checkpoint_kind='inference_only',source_raw=str(path),
                      resume_from=str(path.with_name('resume-00350000.pt')))
        base.atomic_torch_save(source,dest)
    loaded,_,counts=load_policy(dest,group,step)
    assert counts['actor_updates']==step
    original=live(agent.model)
    exported=live(loaded.model)
    assert exported.keys()==original.keys()
    assert all(torch.equal(param,original[k]) for k,param in exported.items())
    after=probe_actions(loaded,group)
    np.testing.assert_array_equal(after,golden)
    return dict(group=group,raw=str(path),ema=str(dest),resume=str(path.with_name('resume-00350000.pt')),
                action_max_error=float(np.abs(after-golden).max()),obs_count=len(golden),
                changed_raw_actions=int(np.any(raw_actions!=after,axis=-1).sum()),**stats)


def main():
    enforce_strict_fp32(EVAL_SEED,label='pilot04/export')
    selected=json.loads((ROOT/'tables/selection.json').read_text())
    records={g:export(g) for g in ('M25','A0')}
    winner=selected['recommended']
    chosen=selected['checkpoint'] if winner=='R0' else records[selected['group']][selected['variant']]
    resume=selected['resume']
    assert Path(chosen).is_file() and Path(resume).is_file()
    if winner=='R0':
        agent,_,_=load_policy(chosen)
        assert len(probe_actions(agent,'M25'))>0
    output=dict(recommended=winner,policy=chosen,raw_resume=resume,checkpoints=records,
                additional_closed_loop_configs=0,updates=0)
    atomic_write_json(ROOT/'tables/deployment.json', output)
    print('DEPLOY',winner,chosen,flush=True)


if __name__=='__main__':
    main()
