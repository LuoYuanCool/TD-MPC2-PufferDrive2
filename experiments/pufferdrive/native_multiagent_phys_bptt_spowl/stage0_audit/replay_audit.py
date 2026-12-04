"""Independent episode-bounded sampler for the mmapped frozen ring."""
import csv
import hashlib
import json
from types import SimpleNamespace

import numpy as np
from common_audit import CK, DATA, RESULTS, SPOWL, SEED, dump, read, torch_inputs


class EpisodeSequenceSampler:
    def __init__(self, arrays, spans, total, episodes, horizon, with_prev=True):
        if horizon not in (1,3,5):
            raise ValueError("Expected horizon 1, 3 or 5")
        self.a=arrays
        self.horizon=horizon
        self.with_prev=with_prev
        self.capacity=len(arrays["obs"])
        self.total=total
        self.first=max(0,total-self.capacity)
        self.start,self.length=np.asarray(spans,dtype=np.int64).T
        self.end=self.start+self.length
        self.kept=np.maximum(self.start,self.first)
        self.eid=np.arange(episodes-len(spans),episodes)
        assert self.end[-1]==total and (self.end[:-1]==self.start[1:]).all()
        assert (self.kept<self.end).all()
        self.count=(self.end-self.kept-horizon).clip(min=0)
        self.eligible=np.flatnonzero(self.count)

    @classmethod
    def from_state(cls,saved,horizon,with_prev=True):
        d=saved["buffer"]["_storage"]["_storage"]
        arrays={k:d[k].numpy() for k in ("obs","action","reward","event","cost","terminated","truncated","episode")}
        return cls(arrays,saved["episode_boundaries"],saved["total_replay_rows"],saved["episodes"],horizon,with_prev)

    def select(self,n,rng):
        ep=rng.choice(self.eligible,size=n)
        anchors=self.kept[ep]+rng.integers(self.count[ep])
        return self.window(ep,anchors)

    def window(self,ep,anchors):
        ep,anchors=np.asarray(ep),np.asarray(anchors)
        assert ((anchors>=self.kept[ep])&(anchors+self.horizon<self.end[ep])).all()
        ar=anchors[:,None]+np.arange(self.horizon+1)
        p=ar%self.capacity
        transitions=p[:,1:]
        term=self.a["terminated"][transitions].astype(bool)
        trunc=self.a["truncated"][transitions].astype(bool)
        ended=term|trunc
        valid=np.column_stack((np.ones(len(ep),bool),np.logical_and.accumulate(~ended[:,:-1],axis=1)))
        have=(anchors-1>=self.kept[ep]) if self.with_prev else np.zeros(len(ep),bool)
        prev=np.zeros_like(self.a["obs"][p[:,0]])
        prev[have]=self.a["obs"][(anchors[have]-1)%self.capacity]
        pa=np.zeros_like(self.a["action"][p[:,0]])
        pa[have]=self.a["action"][p[have,0]]
        return dict(ep=ep,anchors=anchors,absolute=ar,physical=p,obs=self.a["obs"][p],terminated=term,truncated=trunc,
                    valid=valid,has_prev_frame=have,prev_obs=prev,prev_action=pa,
                    **{k:self.a[k][transitions] for k in ("action","reward","event","cost")})


def synthetic():
    # Retained absolute rows 2..13. Episode 0 starts before FIFO, and
    # episode 1 crosses physical slot 11 -> slot 0.
    cap,total=12,14
    spans=((0,6),(6,8))
    obs=np.zeros((cap,1))
    act=np.zeros((cap,2))
    rew=np.zeros(cap)
    episode=np.zeros(cap,int)
    term=np.zeros(cap)
    trunc=np.zeros(cap,bool)
    event=np.zeros(cap,int)
    for r in range(2,total):
        i=r%cap
        obs[i]=r
        episode[i]=r>=6
        act[i]=r-.25
        rew[i]=r
        term[i]=float(r==5)
        trunc[i]=r==13
    arrays=dict(obs=obs,action=act,reward=rew,episode=episode,terminated=term,truncated=trunc,event=event,cost=event)
    s=EpisodeSequenceSampler(arrays,spans,total,2,3)
    a=s.window([0,1,1],[2,6,10])
    assert a["has_prev_frame"].tolist()==[False,False,True]
    assert a["physical"][-1].tolist()==[10,11,0,1]
    assert a["terminated"][0,-1] and a["truncated"][-1,-1] and a["valid"].all()
    assert a["prev_obs"][-1,0]==9 and a["prev_action"][-1,0]==9.75
    assert a["obs"][-1,:,0].tolist()==[10,11,12,13] and a["reward"][-1].tolist()==[11,12,13]
    damaged=term.copy()
    damaged[11]=True
    probe=EpisodeSequenceSampler(arrays|dict(terminated=damaged),spans,total,2,3).window([1],[10])
    assert probe["valid"][0].tolist()==[True,False,False]
    try:
        s.window([0],[3])
    except AssertionError:
        return dict(wrap=True,fifo_partial=True,prev=True,terminal_and_truncation=True,cross_boundary_rejected=True)
    raise ValueError("Cross-episode window was accepted")


def log_rows(first):
    log=SPOWL/"logs/episodes.jsonl"
    out={}
    with log.open() as f:
        for line in f:
            r=json.loads(line)
            if r["replay_episode"]>=first:
                out[r["replay_episode"]]=r
    return out


def partition(s,logs,validation):
    candidates=[]
    removed=0
    for i,eid in enumerate(s.eid):
        r=logs[eid]
        if r["scenario_id"] in validation:
            removed+=1
        else:
            candidates.append(dict(episode_id=int(eid),scenario_id=r["scenario_id"],map_id=r["map_id"],
                        absolute_start=int(s.start[i]),kept_start=int(s.kept[i]),end_exclusive=int(s.end[i])))
    keys=np.array(sorted({r["scenario_id"] for r in candidates}))
    hold=set(np.random.default_rng(SEED).permutation(keys)[:round(len(keys)*.2)])
    counts={}
    ids={}
    for name in ("train","holdout"):
        rows=[r for r in candidates if (r["scenario_id"] in hold)==(name=="holdout")]
        with (DATA/f"replay_{name}_episodes.csv").open("w",newline="") as f:
            cw=csv.DictWriter(f,fieldnames=list(rows[0]))
            cw.writeheader()
            cw.writerows(rows)
        ids[name]={r["scenario_id"] for r in rows}
        counts[name]=dict(episodes=len(rows),scenarios=len(ids[name]),path=f"data/replay_{name}_episodes.csv")
    assert not (ids["train"]&ids["holdout"] or (ids["train"]|ids["holdout"])&validation)
    return counts|dict(fixed_validation_scenarios=len(validation),excluded_overlapping_replay_episodes=removed,
                       overlap_train_holdout=0,overlap_with_fixed_validation_after_filter=0)


def verify_span(s,logs):
    start=s.start
    stats=dict(placeholders=0,incoming_rows=0,collisions=0,offroad=0,both_ends=0,terminated=0,truncated=0)
    for i,eid in enumerate(s.eid):
        log=logs[eid]
        a,b=s.kept[i],s.end[i]
        p=np.arange(a,b)%s.capacity
        skip=int(a==start[i])
        d=s.a
        assert s.length[i]==log["episode_length"]+1 and np.all(d["episode"][p]==eid)
        if skip:
            k=p[0]
            assert (np.isnan(d["action"][k]).all() and np.isnan(d["reward"][k]) and np.isnan(d["terminated"][k])
                    and np.isnan(d["cost"][k]) and d["event"][k]==0 and not d["truncated"][k])
        q=p[skip:]
        ep,term,trunc,c=(d[k][q] for k in ("event","terminated","truncated","cost"))
        assert len(q)>0 and np.isin(ep,[0,1,2]).all() and np.array_equal(c,ep!=0)
        assert np.isfinite(d["action"][q]).all() and np.isfinite(d["reward"][q]).all()
        assert np.isin(term,[0,1]).all() and not (term[:-1].any() or trunc[:-1].any())
        assert bool(term[-1]|trunc[-1]) if term.dtype.kind=="b" else bool(term[-1] or trunc[-1])
        assert bool(term[-1])==log["terminated"] and bool(trunc[-1])==log["truncated"]
        count=np.array([(ep==1).sum(),(ep==2).sum()])
        orig=[log["collision_steps"],log["offroad_steps"]]
        assert np.array_equal(count,orig) if skip else np.all(count<=orig)
        stats["placeholders"]+=skip
        stats["incoming_rows"]+=len(q)
        stats["collisions"]+=int(count[0])
        stats["offroad"]+=int(count[1])
        stats["both_ends"]+=int(bool(term[-1]) and bool(trunc[-1]))
        stats["terminated"]+=int(bool(term[-1]))
        stats["truncated"]+=int(bool(trunc[-1]))
    assert stats["incoming_rows"]+stats["placeholders"]==s.capacity
    for i in range(0,s.capacity,8192):
        assert np.isfinite(s.a["obs"][i:i+8192]).all()
    return stats


def main():
    saved,_=torch_inputs()
    from trainer.pufferdrive import BatchedReplay
    from collections import deque
    counts={}
    checks=synthetic()
    rng=np.random.default_rng(SEED)
    for k in (1,3,5):
        s=EpisodeSequenceSampler.from_state(saved,k)
        if k==1:
            logs=log_rows(s.eid[0])
            stats=verify_span(s,logs)
            compare=partition(s,logs,{r["scenario_id"] for r in read(SPOWL/"evaluations/full_spowl/step-10000000.json")["scenarios"]})
        original=BatchedReplay(SimpleNamespace(horizon=k,buffer_size=s.capacity,steps=saved["step"],batch_size=256,multitask=False))
        original.episodes=deque(saved["episode_boundaries"])
        original.total_rows=s.total
        keep,num=original.sampling_ranges()
        assert np.array_equal(keep,s.kept[s.eligible]) and np.array_equal(num,s.count[s.eligible])
        w=s.select(12_000,rng)
        p=w["physical"]
        ep=w["ep"]
        assert (np.diff(w["absolute"],axis=1)==1).all() and np.array_equal(p,w["absolute"]%s.capacity)
        assert (s.a["episode"][p]==s.eid[ep,None]).all()
        assert np.array_equal(w["has_prev_frame"],w["anchors"]>s.kept[ep])
        assert (w["prev_obs"][~w["has_prev_frame"]]==0).all()
        assert np.array_equal(w["obs"][:,1:],s.a["obs"][p[:,1:]])
        assert np.array_equal(w["action"],s.a["action"][p[:,1:]])
        assert np.array_equal(w["cost"],w["event"]!=0) and w["valid"].all()
        assert not (w["terminated"][:,:-1]|w["truncated"][:,:-1]).any()
        assert np.array_equal(w["terminated"][:,-1]|w["truncated"][:,-1],w["absolute"][:,-1]==s.end[ep]-1)
        counts[k]=dict(eligible_episodes=len(keep),eligible_anchors=int(num.sum()),sampled=len(ep),
                       exhaustive_prev_valid_fraction=float((num.sum()-len(num))/num.sum()),
                       episode_uniform_prev_valid_fraction=float((1-1/num).mean()),
                       sampled_prev_valid_fraction=float(w["has_prev_frame"].mean()),
                       sampled_end_on_boundary=int((w["terminated"][:,-1]|w["truncated"][:,-1]).sum()))
        if k==5:
            sample=s.select(5400,np.random.default_rng(SEED+19))
            np.savez_compressed(DATA/"replay_matching.npz",obs=sample["obs"][:,:,:225],action=sample["action"],
                                episode=s.eid[sample["ep"]],anchors=sample["anchors"],
                                scenario=np.array([logs[int(e)]["scenario_id"] for e in s.eid[sample["ep"]]]))
        print(f"Replay H={k}: {len(ep)} windows exact, {int(num.sum())} legal anchors",flush=True)
    dig=hashlib.sha256()
    with CK.open("rb") as f:
        while block:=f.read(1<<23):
            dig.update(block)
    writer=saved["buffer"].get("_writer",{})
    cursor=writer.get("_cursor",writer.get("cursor"))
    if cursor is not None:assert cursor==s.total%s.capacity
    dump(RESULTS/"stage0_replay_sequence_audit.json",dict(status="PASS",checkpoint=str(CK),sha256=dig.hexdigest(),
         steps=saved["step"],updates=saved["updates"],capacity=s.capacity,total_replay_rows=s.total,first=s.first,
         total_episodes=saved["episodes"],retained_episodes=len(s.eid),fifo_partial_episodes=int((s.kept>s.start).sum()),
         fifo_lost_prefix_rows=int((s.kept-s.start).sum()),writer_cursor=cursor,replay_fields=list(saved["buffer"]["_storage"]["_storage"].keys()),
         semantics="r=start is an observation-only placeholder; an action executed from state obs[r] is stored with reward, event, flags and next obs on row r+1.",
         verified_against=str(SPOWL/"logs/episodes.jsonl"),episode_checks=stats,horizons=counts,split=compare,synthetic=checks,
         seed=SEED))
    print("Replay ring, transition alignment, group split and SHA-256 verified.",flush=True)


if __name__=="__main__":
    main()
