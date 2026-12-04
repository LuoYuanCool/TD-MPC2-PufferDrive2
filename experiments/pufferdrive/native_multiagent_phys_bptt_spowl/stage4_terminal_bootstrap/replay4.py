"""Reproduce exact 32 historical CostReplay draws and derive observable prior history."""
from pathlib import Path
import numpy as np
import torch

from setup4 import DATA,STAGE0,SPOWL,read,modules
modules()
from association import associations,matcher,probe,steps
from gradient_checks import packed_source
from replay_mix import UpdateBatches
from spowl_agent import CostReplay
from offline_common import restore_rng


def history_np(old,current,move,enabled):
    n=len(current)
    h=np.zeros((n,31,4),np.float32)
    has=np.zeros((n,31),bool)
    for k in np.flatnonzero(enabled):
        x,y=probe.partner(old[k]),probe.partner(current[k])
        ego_motion=matcher.ego_replay(old[k],move[k])
        for i,j in associations(x,y,ego_motion)[0].items():
            h[k,j]=steps(x[i],y[j],ego_motion)[1]
            has[k,j]=True
    return h,has


def exact_batches(agent,state):
    replay=CostReplay(agent.cfg)
    replay.restore(state)
    restore_rng(state["rng"])
    td,h,has,anchor_count=packed_source(state,replay)
    # Audit row alignment from the actual sampled TensorDict before formatting.
    flags=td["terminated"][:,1:].bool()
    trunc=td["truncated"][:,1:].bool()
    event=td["event"][:,1:]
    cost=td["cost"][:,1:]
    assert ((event>=0)&(event<=2)).all() and torch.equal(cost,event.ne(0).to(cost.dtype))
    assert not (flags[:,:-1]|trunc[:,:-1]).any()
    batch=UpdateBatches(td,replay)
    stats=dict(real_windows=32*256,real_transitions=32*256*3,with_partner_predecessor_frames=anchor_count,
               event_steps=int(event.ne(0).sum()),terminal_steps=int(flags.sum()),timeout_steps=int(trunc.sum()),
               incident_and_goal_same_step=int((event.ne(0)&flags).sum()),
               terminal_and_trunc_same_step=int((flags&trunc).sum()))
    # Event alone is not a terminal cause. Match terminal sampled episodes to
    # the independent saved native trip outcome and absolute row boundaries.
    wanted=set(td["episode"][:,-1][flags[:,-1]|trunc[:,-1]].cpu().tolist())
    episodes={}
    import json
    with (SPOWL/"logs/episodes.jsonl").open() as f:
        for line in f:
            d=json.loads(line)
            id0=d["replay_episode"]
            if id0 in wanted:
                episodes[id0]=d
    assert len(episodes)==len(wanted)
    end=(flags[:,-1]|trunc[:,-1])
    batches_ids=td["episode"][:,-1][end].cpu().tolist()
    for id0,term,tout in zip(batches_ids,flags[:,-1][end].cpu().tolist(),trunc[:,-1][end].cpu().tolist(),strict=True):
        d=episodes[id0]
        assert term==bool(d["success"])==bool(d["terminated"]) and tout==bool(d["truncated"])
    stats["reached_goal_disagreements"]=0
    return batch,h,has,stats
