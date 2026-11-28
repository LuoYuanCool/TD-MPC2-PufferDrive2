"""Calibrate the cost constraint from the exact historical Replay window measure."""
from collections import deque
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent/"native_multiagent_ddr_v1_struct_enc_10m"
sys.path.insert(0, str(ROOT.parents[2]/"tdmpc2"))
from trainer.pufferdrive import BatchedReplay

GAMMA = .997
HORIZON = 3


def event_cost(events):
    return (events == 1) | (events == 2)


def cost_to_go(cost, gamma=GAMMA):
    result = np.zeros(len(cost)+1, dtype=np.float64)
    for i in range(len(cost)-1, -1, -1):
        result[i] = cost[i] + gamma*result[i+1]
    return result


def windows(sequence, horizon=HORIZON):
    return np.lib.stride_tricks.sliding_window_view(sequence, horizon+1)


def main():
    torch.set_num_threads(1)
    path = BASE/"checkpoints/resume.pt"
    saved = torch.load(path, mmap=True, map_location="cpu", weights_only=False)
    if (saved["step"], saved["updates"]) != (10_000_000,)*2:
        raise ValueError("The baseline 10M checkpoint is required")
    storage = saved["buffer"]["_storage"]["_storage"]
    capacity = len(storage["obs"])
    fields = ("obs","action","reward","event","terminated","truncated","episode")
    if not all(k in storage for k in fields):
        raise ValueError(f"Missing baseline replay fields: {sorted(set(fields)-storage.keys())}")
    arrays = {k:storage[k].numpy() for k in fields if k!="obs"}
    spans = list(saved["episode_boundaries"])
    total = saved["total_replay_rows"]
    first = total-capacity
    if spans[-1][0]+spans[-1][1]!=total or any(a+n!=b for (a,n),(b,_) in zip(spans,spans[1:])):
        raise ValueError("Incomplete absolute FIFO episode boundaries")
    logs = {}
    first_id = saved["episodes"]-len(spans)
    with (BASE/"logs/episodes.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["replay_episode"]>=first_id:
                logs[row["replay_episode"]] = row
    sampler = BatchedReplay(SimpleNamespace(horizon=HORIZON, buffer_size=capacity,
                                           steps=saved["step"], batch_size=256, multitask=False))
    sampler.episodes = deque(spans)
    sampler.total_rows = total
    begins, counts = sampler.sampling_ranges()
    legal = dict(zip(begins.astype(int),counts.astype(int)))
    means = []
    all_events = np.zeros(3,dtype=np.int64)
    cropped = cropped_rows = placeholders = both_ends = 0
    for eid,(start,length) in enumerate(spans,first_id):
        kept = max(start,first)
        idx = np.arange(kept,start+length)%capacity
        s = {k:v[idx] for k,v in arrays.items()}
        log = logs[eid]
        if not (len(idx) and length==1+log["episode_length"] and (s["episode"]==eid).all()):
            raise ValueError(f"Misaligned episode {eid}")
        skip = int(kept==start)
        events = s["event"][skip:]
        labels = s["terminated"][skip:]
        time_limit = s["truncated"][skip:]
        if skip:
            placeholders+=1
            if not (np.isnan(s["action"][0]).all() and np.isnan(s["reward"][0])
                    and np.isnan(s["terminated"][0]) and not s["truncated"][0] and s["event"][0]==0):
                raise ValueError(f"Invalid initial row in episode {eid}")
        else:
            cropped+=1
            cropped_rows+=kept-start
        if not (np.isfinite(s["action"][skip:]).all() and np.isfinite(s["reward"][skip:]).all()
                and np.isin(events,[0,1,2]).all() and np.isin(labels,[0,1]).all()
                and not (labels[:-1].any() or time_limit[:-1].any()) and (labels[-1] or time_limit[-1])
                and bool(labels[-1])==log["terminated"] and bool(time_limit[-1])==log["truncated"]):
            raise ValueError(f"Invalid transition rows in episode {eid}")
        both_ends+=int(bool(labels[-1]) and bool(time_limit[-1]))
        cnt = np.bincount(events,minlength=3)
        expected = [log["collision_steps"],log["offroad_steps"]]
        if (skip and cnt[1:].tolist()!=expected) or (not skip and (cnt[1:]>expected).any()):
            raise ValueError(f"Historical event counts differ for episode {eid}")
        all_events += cnt
        if kept in legal:
            # A clipped first row has an incoming action. Its outgoing
            # action is on the next stored row, just as for a full episode.
            gt = cost_to_go(event_cost(s["event"][1:]))
            w = windows(gt)
            if len(w)!=legal.pop(kept):
                raise ValueError("Window count differs from BatchedReplay")
            means.append(float(w.mean()))
    assert not legal and sum(all_events)+placeholders==capacity
    for start in range(0,capacity,8192):
        if not torch.isfinite(storage["obs"][start:start+8192]).all():
            raise ValueError("Nonfinite observation in the historical Replay")
    expected = float(np.mean(means))
    out = dict(checkpoint=str(path), steps=saved["step"], updates=saved["updates"],
               storage_rows=capacity, original_episode_count=saved["episodes"],
               replay_field_names=list(fields), chronological_rows=[first,total],
               episodes_retained=len(spans), episodes_complete=len(spans)-cropped,
               cropped_fifo_episodes=cropped, missing_prefix_rows=cropped_rows,
               initial_placeholders=placeholders, valid_transitions=int(sum(all_events)),
               event_counts=dict(zip(("normal","collision","offroad"),map(int,all_events))),
               endpoints_both_terminal_and_truncated=both_ends,
               eligible_episodes=len(means), legal_windows=int(sum(counts)),
               window_state_occurrences=int(sum(counts))*(HORIZON+1), horizon=HORIZON,
               action_event_alignment="Row r>0 stores incoming action/reward/event and resultant observation; "
                                      "state row t has outgoing cost on row t+1. Cross-checked episode counts and boundaries.",
               sampler_weighting="Equal eligible episodes, equal legal starts inside each, equal four state positions. "
                                 "Overlaps counted repeatedly. FIFO-retained suffix extends to original episode end.",
               gamma_cost=GAMMA, empirical_cost_expectation=expected, cost_limit=.5*expected)
    (ROOT/"configs/cost-budget.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out,indent=2))


if __name__=="__main__":
    main()
