"""Pilot 08. One branch per process, retaining the Pilot 05 collection and actor."""
import argparse
from contextlib import ExitStack
import fcntl
import json
import math
from pathlib import Path
import signal
from time import perf_counter
from unittest.mock import patch
import torch
import local04

ROOT = Path(__file__).resolve().parent
local04.root = ROOT
local04.activate()
import runtime05
from runtime04 import prev, base, FIELDS, Planner, LOGS
import train_optim
from objective08 import Extra, EVERY, AVC, BC

START, END = 350000, 370000
NAME = 'vehicle_v1/pilot_08_avc'
PARENT = ROOT.parent / 'pilot_05_ego/R0-LR/checkpoints/resume-00350000.pt'
GROUPS = ('B','C','D','E')


def settings(parent, group):
    s = dict(parent)
    s.update(experiment=NAME, group=group, start_updates=START, route_end=END,
             initialization='vehicle_v1/pilot_05_ego/R0-LR', parent=str(PARENT),
             parent_id=dict(path=str(PARENT),group='R0-LR',updates=START),
             methods={g:'D' for g in GROUPS}, training_order=list(GROUPS),
             formal_new_updates={g:END-START for g in GROUPS},
             milestones=[END],
             evaluation_steps=[END], primary='outside SDC safe arrival, EMA 370K',
             evaluation='WOMD SDC log replay, raw and EMA',
             actor_lr_parent=1e-4,auxiliary={'B':'AVC','C':'BC','D':'AVC+BC','E':'AVC+continuation'}[group],
             data_id=json.loads((ROOT/'data/identity.json').read_text())['train'],
             extra_every=EVERY, avc_weight=AVC if group!='C' else 0., bc_weight=BC if group!='B' else 0.)
    return s


class Average(runtime05.Average):
    def identity(self):
        return dict(super().identity(), experiment=NAME)


class Run(prev.Runtime):
    def __init__(self, stack, group, out, logs):
        src = out/'checkpoints/resume.pt'
        fork = not src.exists()
        if fork:
            src = PARENT
        saved = torch.load(src, map_location='cpu', mmap=True, weights_only=False)
        old = saved['spec']
        if fork:
            assert (saved['experiment'],saved['group'],saved['gradient_updates']) == (
                runtime05.EXPERIMENT, 'R0-LR', START)
        stack.enter_context(patch.object(train_optim,'digest',runtime05.digest))
        with patch.object(prev,'EXPERIMENT',runtime05.EXPERIMENT if fork else NAME), \
             patch.object(prev,'spec_for',return_value=old):
            super().__init__(stack,'R0-LR' if fork else group,END,out,logs,src,test=fork)
        self.route, self.spec = group, settings(old,group)
        if fork:
            self.initial = {k:saved[k] for k in FIELDS}
            self.wall0 = self.train_seconds = self.eval_seconds = self.io_seconds = 0.
            self.downtime = self.planning_seconds = self.online._seconds = 0.
            prev.restore_logs(logs,out,None)
        elif old != self.spec:
            raise ValueError('Resume settings changed')
        self.test = False
        self.planner = Planner(self.ag, self.online.read)
        ema = saved['ema']
        if fork:
            assert (ema['group'],ema['experiment']) == ('R0-LR',runtime05.EXPERIMENT)
            ema = dict(ema,group=group,experiment=NAME,seconds=0.,io_seconds=0.)
        self.avg = Average(self,ema)
        self.extra = Extra(self,stack)
        if fork:
            base.atomic_write_json(out/'configs/resolved.json',dict(**self.spec,runtime=self.runtime))
        print('RESTORED',group,self.updates,'ema',self.avg.count,'replay',self.rep.total_rows,
              'actor_lr',self.ag.pi_optim.param_groups[0]['lr'])

    def counts(self):
        return dict(super().counts(),new_updates=self.updates-START,ema_count=self.avg.count)

    def weights(self):
        return dict(super().weights(),experiment=NAME,variant='raw',parent_id=self.spec['parent_id'])

    def full(self):
        state = super().full()
        state['ema'] = self.avg.pack()
        return state

    def export(self):
        path = self.out/'checkpoints'
        raw = self.weights()
        base.atomic_torch_save(raw,path/f'step-{self.updates:08d}.pt')
        ema = dict(raw,variant='ema',model=dict(raw['model'],**self.avg.shadow))
        base.atomic_torch_save(ema,path/f'inference-ema-{self.updates:08d}.pt')


class Steps:
    def start(self,state,actions,row,data,starts,sampled):
        assert row['eligible'] == row['primary']['called']

    def updated(self,state,stats):
        state.avg.updated(state.updates)


def train(group, stop_at):
    out = ROOT/group
    for folder in ('logs','checkpoints','configs'):
        (out/folder).mkdir(exist_ok=True,parents=True)
    done = out/'logs/complete.json'
    with ExitStack() as stack:
        lock = stack.enter_context((out/'train.lock').open('a'))
        fcntl.flock(lock,fcntl.LOCK_EX)
        if done.exists():
            assert json.loads(done.read_text())['gradient_updates']==END
            print(group,'already complete')
            return
        logs = {k:stack.enter_context((out/'logs'/f'{k}.jsonl').open('a+',buffering=1)) for k in LOGS}
        state = Run(stack,group,out,logs)
        pause = False
        def request_pause(sig,frame):
            nonlocal pause
            pause = True
        for sig in (signal.SIGINT,signal.SIGTERM):
            signal.signal(sig,request_pause)
        probe = Steps()
        last,t = state.updates,perf_counter()
        while state.updates < stop_at:
            state.vector(probe=probe)
            u = state.updates
            if u == START+16 or u % 512 == 0 or u == stop_at or pause:
                if not math.isfinite(float(state.monitor.actor)):
                    raise FloatingPointError(f'Actor gradient at {u}')
                print(base.now_iso(),group,u,'updates/s',round((u-last)/(perf_counter()-t),2),
                      'ema',state.avg.count,'lambda',round(state.pid.readings['lambda_eff'],5),
                      'peakMiB',int(torch.cuda.max_memory_allocated()/2**20),
                      {k:round(float(v),6) for k,v in state.extra.terms.items()})
                last,t = u,perf_counter()
            if u % 2000 == 0 or u == stop_at or pause:
                state.checkpoint()
                if pause:
                    raise SystemExit(75)
                if u in (354000,360000):
                    state.export()
        if state.updates == END:
            state.export()
            base.atomic_write_json(done,dict(**state.counts(),group=group,timestamp=base.now_iso()))
            print('FINISHED',group,END)


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('group',choices=GROUPS)
    p.add_argument('--stop-at',type=int,default=END)
    args=p.parse_args()
    if not START < args.stop_at <= END or args.stop_at % 16:
        p.error('Stop at a 16-update boundary in (350000, 370000]')
    train(args.group,args.stop_at)
