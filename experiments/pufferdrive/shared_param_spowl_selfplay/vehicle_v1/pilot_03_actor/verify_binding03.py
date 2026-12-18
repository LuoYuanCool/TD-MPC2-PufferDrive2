"""Read-only R1 restart test, with scratch logs and no steps or samples."""
from contextlib import ExitStack
from tempfile import TemporaryDirectory
from pathlib import Path
import json
import os
import torch
from train03 import ExactSteps
from runtime03 import ROOT, Runtime, LOGS, base, calibration
from planner02 import Planner


def main():
    path = ROOT/'R1/checkpoints/resume-00320000.pt'
    result = ROOT/'reports/R1_binding_restore_320k.json'
    if result.exists():
        rec = json.loads(result.read_text())
        assert rec['pass'] and rec['alpha'] == calibration()['alpha'] and rec['source'] == str(path)
        print(rec)
        return
    saved = torch.load(path, weights_only=False, map_location='cpu', mmap=True)
    assert saved['group']=='R1' and saved['gradient_updates']==320000 and saved['alpha']==calibration()['alpha']
    with ExitStack() as stack:
        tmp = Path(stack.enter_context(TemporaryDirectory(dir=ROOT/'build/cache',prefix='r1-restore-')))
        for name in ('logs','configs','checkpoints'):
            (tmp/name).mkdir()
        (tmp/'checkpoints/resume.pt').symlink_to(path)
        streams = {}
        for k in LOGS:
            name = k+'.jsonl'
            # Give the regular resume loader only the committed prefix of a private copy.
            with (ROOT/'R1/logs'/name).open('rb') as original:
                block = original.read(saved['offsets'][k])
            assert len(block)==saved['offsets'][k]
            (tmp/'logs'/name).write_bytes(block)
            streams[k]=stack.enter_context((tmp/'logs'/name).open('a+',buffering=1))
        state = Runtime(stack,'R1',tmp,streams)
        assert not state.fork and state.updates == 320000 and isinstance(state.planner, Planner)
        assert state.imported['moments_and_counts_exact']
        check = ExactSteps(state)
        binding = check.binding.copy()
        assert Path(binding['source']).resolve() == path.resolve()
        assert binding['bound_to_live_learner'] and binding['alpha']==saved['spec']['alpha']
        binding.update(source=str(path), actor_updates=int(state.ag.model.actor_update_count),
                       pid_updates=state.pid.total['n'], readout_updates=state.online.updates,
                       planner=type(state.planner).__name__, replay_cursor=state.imported['cursor'],
                       optimizer_exact=True, added_updates=0, added_world_steps=0, isolated_logs=True)
        assert all(binding[k]==320000 for k in ('actor_updates','pid_updates','readout_updates'))
        binding['pass']=True
    base.atomic_write_json(result, binding)
    print(result, binding)


if __name__=='__main__':
    main()
