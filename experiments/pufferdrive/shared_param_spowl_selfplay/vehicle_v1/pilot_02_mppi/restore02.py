"""Non-formal parity test. No branch files are read or touched other than original D."""
import argparse
from contextlib import ExitStack, contextmanager
from copy import deepcopy
import gc
import io
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from train02 import (Runtime, base, PARENT, REPORTS, LOGS, check_equal,
                     source_hashes, fingerprint, parent_stat)
from pilot_model import policy_actions
from train_optim import optimizers


@contextmanager
def disposable(route,out,source=PARENT,*,production=False):
    logs={k:io.StringIO() for k in LOGS}
    with ExitStack() as stack:
        state=Runtime(stack,route,330000,out,logs,source,test=True)
        # Identical eager WM updates keep graph warmup out of the numerical comparison.
        state.learner._wm_update_captured.disabled=not production
        print('Restored isolated',route,source.name,state.updates,flush=True)
        yield state


def snapshot(x):
    if torch.is_tensor(x):
        return x.detach().cpu().clone() if not x.is_meta else x
    if isinstance(x,dict):
        return {k:snapshot(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):
        return [snapshot(v) for v in x]
    return deepcopy(x)


class Probe:
    def __init__(self):
        self.result={'loss_and_gradient':[]}

    def start(self,state,actions,row,data,starts,sampled):
        s=self.result
        s['executed']=actions.copy()
        s['native_next']=state.env.actor_observations().copy()
        s['starts']=starts.copy()
        s['samples']=snapshot(dict(data.items()))
        s['inserted']=snapshot([(t[0],t[1],t[2],t[-1]) for t in state.rep.full])
        s['uids']=[x['uid'] for x in state.col.committed]
        s['rows']=state.rep.total_rows
        s['sample_rng']=snapshot(state.rep.rng.bit_generator.state)
        s['pending_marks']=state.col.assignment_state()
        s['sample_marks']=snapshot(sampled)
        s['calls']=snapshot(row['calls'])
        if s['calls']:
            s['calls'].pop('timing',None)

    def updated(self,state,stats):
        s=self.result
        if not s['loss_and_gradient']:
            s['first_groups']=snapshot(state.monitor.marks)
        s['loss_and_gradient'].append((snapshot(dict(stats)),snapshot(state.monitor.actor),
                                       snapshot(state.monitor.reader)))

    def finish(self,state):
        s=self.result
        s['pid']=snapshot(state.pid.state_dict())
        s['imagination']=state.learner.imagination_rng.clone()
        s['rng']=snapshot(base.rng_state())
        s['next_actor']=policy_actions(state.ag,state.env.actor_observations()[state.env.active_mask.astype(bool)])
        s['model']=snapshot(state.ag.model.state_dict())
        s['readout']=snapshot(state.online.read.state_dict())
        s['scale']=snapshot(state.ag.scale.state_dict())
        s['adam']=snapshot({k:o.state_dict() for k,o in optimizers(state.ag,state.online).items()})
        return s


def one(state, **kind):
    state.monitor.first=True  # Sample identical per-group hooks after in-memory and disk continuations.
    p=Probe()
    state.vector(probe=p,**kind)
    return p.finish(state)


def compare(a,b,discard=False):
    omitted={'calls','pending_marks','sample_marks'} if discard else set()
    for field in a:
        if field not in omitted:
            check_equal(a[field],b[field],field)
    return dict(exact=True,fields=[k for k in a if k not in omitted],
                actor_actions=len(a['next_actor']),inserted=len(a['uids']),n_updates=len(a['loss_and_gradient']),
                calls=len(b['calls']['keys']) if b['calls'] else 0,rows=a['rows'],
                first_loss=float(a['loss_and_gradient'][0][0]['total_loss']))


def clean_memory():
    gc.collect()
    torch.cuda.empty_cache()


def test(tmp):
    print('Checking D import, no branch output',flush=True)
    with disposable('T0',tmp,production=True) as t0:
        result0=one(t0,disable=True)
        imported=t0.imported
    del t0
    clean_memory()
    with disposable('T1',tmp,production=True) as t1:
        result1=one(t1,disable=True)
        no_plan=compare(result0,result1)
        check_equal(imported,t1.imported,'parent')
    del t1,result0,result1
    clean_memory()
    print('T0 and T1 off:',no_plan,flush=True)
    initial=tmp/'eligible.pt'
    mid=tmp/'active.pt'
    with disposable('T1',tmp) as before:
        # The genuine 300K in-flight episodes keep the actor until native reset.
        resets=[]
        for i in range(90):
            row=before.vector()
            assert row['calls'] is None
            resets.extend(row['resets'])
            if before.col.selected.any():
                break
        assert before.col.selected.any()
        # Exercise the exact full checkpoint serialization on a temporary copy.
        base.atomic_torch_save(before.full(),initial)
        x=one(before,disable=True)
    del before
    clean_memory()
    with disposable('T1',tmp,initial) as shadow:
        y=one(shadow,discard=True)
        assert y['calls'] and len(y['calls']['keys'])>0 and y['inserted']
        isolation=compare(x,y,discard=True)
    del shadow,x,y
    clean_memory()
    print('S discard vs off:',isolation,flush=True)
    with disposable('T1',tmp,initial) as live:
        first=live.vector()
        assert first['primary']['called'] and (live.col.flags&8).any()
        base.atomic_torch_save(live.full(),mid)
        x=one(live)
    del live
    clean_memory()
    with disposable('T1',tmp,mid) as reopened:
        assert (reopened.col.flags&8).any()
        y=one(reopened)
        assert y['calls'] and len(y['calls']['keys'])>0
        reentry=compare(x,y)
    print('Mid-scene T1 save/restore:',reentry,flush=True)
    return dict(common=no_plan,shadow=isolation,active_restore=reentry,resets=resets,
                first_active=first['primary'],imported=imported,atol=0,rtol=0,
                disposable_updates=16*(2+len(range(i+1))+1+1+2+1),formal_updates=0,
                production_graph_common=True,eager_shadow_midpoint=True)


def main():
    REPORTS.mkdir(exist_ok=True)
    signature=source_hashes()
    stat=parent_stat()
    with TemporaryDirectory(dir=REPORTS,prefix='restore-') as tmp:
        result=test(Path(tmp))
    assert parent_stat()==stat and source_hashes()==signature
    result.update({'pass':True,'parent_stat':stat,'parent_sha256':fingerprint(PARENT),
                   'source':signature,'timestamp':base.now_iso()})
    base.atomic_write_json(REPORTS/'restore.json',result)
    print('Restore checks passed.',flush=True)


if __name__=='__main__':
    main()
