"""Raw T1/T0 continuations. No EMA forward calls in the learner process."""
import argparse
from contextlib import ExitStack
import fcntl
import json
import math
import os
import signal
import subprocess
from time import perf_counter

import torch
from runtime04 import Runtime, ROOT, GROUPS, START, END, ORIGIN, FULL, LOGS, base, prev, check_equal, freeze


def init_check(state):
    record=ROOT/'reports'/f'{state.route}_330k_init.json'
    if not record.exists():
        subprocess.run(['./run.sh','eval04.py','--group',state.route,'--step',str(START),'--init-check'],
                       cwd=ROOT,check=True)
    proof=json.loads(record.read_text())
    assert proof['passed'] and proof['action_max_abs']==0 and proof['group']==state.route
    assert proof['verified_keys']==len(state.avg.names) and proof['ema_count']==0


class ExactSteps:
    def __init__(self,state):
        self.first=state.updates+1

    def start(self,state,actions,row,data,starts,sampled):
        if state.planner is None:
            assert state.route=='A0' and row['calls'] is None and not row['primary']['called']
            assert row['actor']==row['all'] and not row['primary']['changed']
        else:
            assert state.route=='M25' and row['eligible']==row['primary']['called']

    def updated(self,state,stats):
        k=state.updates
        state.avg.updated(k)
        if k==self.first or k in state.spec['evaluation_steps']:
            assert k==state.online.updates==int(state.ag.model.actor_update_count)==state.pid.total['n']
            assert state.avg.count==max(k-START,0)
            if k==self.first:
                # Inspect this actual update, including the three Adam counters.
                verified={}
                for name,opt,offset in [('model',state.ag.optim,0),('actor',state.ag.pi_optim,0),
                            ('readout',state.online.opt,state.online.info['offline_updates'])]:
                    steps={int(x['step']) for x in opt.state.values() if 'step' in x}
                    assert steps=={k+offset},(name,steps,k)
                    verified[name]=steps.pop()
                info=dict(step=k,group=state.route,ema_count=state.avg.count,optimizer_steps=verified,
                          objectives=state.imported['objectives'],planner=bool(state.planner),
                          grad_norm=float(stats['grad_norm']),actor_grad_norm=float(state.monitor.actor))
                assert all(math.isfinite(info[x]) for x in ('grad_norm','actor_grad_norm'))
                base.atomic_write_json(state.out/'configs'/f'first-{k:08d}.json',info)
                print('FIRST',info,flush=True)
        if k not in state.spec['evaluation_steps']:
            return
        inner=k+10000-(state.vstep-1)*16
        assert inner==(8 if k==345000 else 16)
        path=state.out/'checkpoints'/f'step-{k:08d}.pt'
        weights=state.weights()
        weights.update(checkpoint_kind='evaluation_only',update_in_vector=inner)
        if path.exists():
            saved=torch.load(path,map_location='cpu',mmap=True,weights_only=False)
            for name in ('experiment','spec','group','gradient_updates','model','scale','readout_updates'):
                check_equal(saved[name],weights[name],name)
            check_equal(saved['readout']['params'],weights['readout']['params'],'readout')
        else:
            base.atomic_torch_save(weights,path)
        state.avg.save(state)
        base.write_jsonl(state.logs['milestones'],dict(step=k,inner=inner,path=str(path),
            actor=int(state.ag.model.actor_update_count),readout=state.online.updates,ema_count=state.avg.count))
        print('EXACT',state.route,k,'inner',inner,'ema_count',state.avg.count,flush=True)


def train(group):
    out=ROOT/group
    for name in ('logs','checkpoints','configs'):
        (out/name).mkdir(parents=True,exist_ok=True)
    ck=out/'checkpoints'
    complete=out/'logs/complete.json'
    with ExitStack() as stack:
        lock=stack.enter_context((ROOT/'logs/train.lock').open('a+'))
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        freeze()
        if complete.exists():
            done=json.loads(complete.read_text())
            assert done['gradient_updates']==END and done['group']==group and done['ema_count']==20000
            assert (ck/'resume-00350000.pt').is_file() and (ck/'final.pt').is_file()
            print(group,'already complete')
            return
        request=dict(save=False,stop=False)
        def handle(sig,_):
            request['save']=True
            request['stop'] |= sig!=signal.SIGUSR1
        for sig in (signal.SIGUSR1,signal.SIGINT,signal.SIGTERM):
            signal.signal(sig,handle)
        logs={k:stack.enter_context((out/'logs'/f'{k}.jsonl').open('a+',buffering=1)) for k in LOGS}
        state=Runtime(stack,group,out,logs)
        print('RESTORED',group,'pid',os.getpid(),'source',state.imported['source'],'updates',state.updates,
              'planner',bool(state.planner),'lambda',state.pid.readings['lambda_eff'],
              'lr',{k:info['lr'] for k,info in state.imported['after'].items()},
              'selected',int(state.col.selected.sum()),'ema_count',state.avg.count,flush=True)
        if state.updates in state.spec['milestones']:
            prev.link_once(ck/'resume.pt',ck/f'resume-{state.updates:08d}.pt')
        if state.updates>=START:
            init_check(state)
        probe=ExactSteps(state)
        last=state.updates
        t=perf_counter()
        while state.updates<END:
            k=state.updates
            row=state.vector(probe=probe)
            u=state.updates
            assert u==k+16 and state.avg.step==u
            elapsed=perf_counter()-t
            if u==probe.first+15 or u%2000==0 or elapsed>=60:
                print(base.now_iso(),group,u,'updates +',u-ORIGIN[group],'speed',round((u-last)/elapsed,3),
                      'lambda',state.pid.readings['lambda_eff'],'plans',row['primary']['called'],
                      'ema_count',state.avg.count,'peak MiB',round(torch.cuda.max_memory_allocated()/2**20),flush=True)
                t=perf_counter()
                last=u
            if u%2000==0 or request['save'] or k//5000!=u//5000:
                state.checkpoint()
                if request['stop']:
                    print('PAUSED',group,u,flush=True)
                    raise SystemExit(75)
                request['save']=False
            if u==START:
                init_check(state)
        state.verify()
        assert state.updates==END and state.vstep==22500 and state.avg.count==20000
        assert all((ck/f'step-{s:08d}.pt').exists() for s in state.spec['evaluation_steps'])
        assert all((ck/f'resume-{s:08d}.pt').exists() for s in state.spec['milestones'])
        prev.link_once(ck/f'step-{END:08d}.pt',ck/'final.pt')
        base.atomic_write_json(complete,dict(**state.counts(),group=group,timestamp=base.now_iso(),
                    final_metrics=state.metrics,pid=state.pid.readings,lifecycle=state.col.lifecycle_summary(END),
                    sampling=state.env.sampling_summary()))
        print('FINISHED',group,state.updates,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--group',required=True,choices=GROUPS)
    train(parser.parse_args().group)
