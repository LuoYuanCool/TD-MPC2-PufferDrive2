"""Two aligned one-use queues: task until first event, safety through true end."""
from collections import deque, Counter
from pathlib import Path
import sys
import numpy as np
import torch
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from C_v8.cv8_replay import Replay as V8Replay, L_REF, Collector


def returns(events):
    y=np.empty(len(events),np.float32)
    tail=0.
    for j in reversed(range(len(events))):
        tail=float(bool(events[j]))+.997*tail
        y[j]=tail
    return y


def complete_parent(replay):
    """FIFO may retain a partial oldest life. There is no H=3 filter here."""
    capacity=replay['capacity']
    f=replay['fields']
    e=f['native_event'].numpy()
    end=(f['terminated'].bool() | f['time_limit'].bool()).numpy()
    ids=[]; labels=[]
    for start,n in replay['spans']:
        if start < replay['total_rows']-capacity: continue
        idx=np.arange(start,start+n-1)%capacity
        nxt=(idx+1)%capacity
        assert n>=2 and end[nxt[-1]] and not end[nxt[:-1]].any()
        ids.append(idx)
        labels.append(returns(e[nxt]))
    return np.concatenate(ids),np.concatenate(labels),np.array([v[0] for v in labels]),np.array(list(map(len,ids)))


class Replay(V8Replay):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.full=deque()
        self.pending=[]
        self.mc=Counter()

    def add(self,td):
        super().add(td)
        if not (td['terminated'][-1] or td['time_limit'][-1]):
            raise ValueError('Artificial termination in safety queue')
        # All C_v9 episodes complete after 200K, including those in flight at fork.
        y=torch.from_numpy(returns(td['event'][1:].numpy()))
        x=torch.cat([td[k][:-1] for k in ('obs','condition','task_clock')],-1)
        self.full.append((x,td['action'][1:].clone(),y))
        self.pending.append(float(y[0]))
        self.mc.update(completed=1,completed_actions=len(y),short=int(len(y)<3),
                       first_accident=int(td['event'][1]!=0),any_event=int(y[0]>0))

    def pop_outcome(self,world_steps,remaining_updates):
        task=super().pop_outcome(world_steps,remaining_updates)
        assert len(self.full)==len(self.queue)+(len(self.joint['lengths']) if task is not None else 0)
        if task is None: return None
        n=len(self.joint['lengths'])
        x,a,y=map(torch.cat,zip(*(self.full.popleft() for _ in range(n))))
        self.mc.update(updates=1,vehicles=n,actions=len(y),positive=int((y>0).sum()))
        self.joint.update(safety_vehicles=n,safety_actions=len(y),safety_positive=int((y>0).sum()))
        return task,(x,a,y,1./(n*L_REF))

    def save_state(self):
        return dict(**super().save_state(),full_safety_queue=list(self.full),mc=dict(self.mc),pending=self.pending)
    def restore(self,state):
        super().restore(state)
        if 'full_safety_queue' in state:
            self.full=deque(state['full_safety_queue'])
            self.pending=list(state['pending'])
            self.mc=Counter(state['mc'])
        assert len(self.full)==len(self.queue)
