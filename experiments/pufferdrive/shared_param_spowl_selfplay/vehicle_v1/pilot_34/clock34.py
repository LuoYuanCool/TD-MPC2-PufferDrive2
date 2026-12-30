"""Pilot34 schedule and optional read-only check of the trainer's committed CSV.
Only Python's standard library is needed. This is not a trainer or a measure of gain.
"""
import argparse
import csv
import json
import math
from collections import Counter
from typing import NamedTuple

TOTAL=350_000
PACK=1000
D_END=226_224
FOLLOW=(1000,3000,10000,30000)
BUDGET=dict(base=96,calibration=96,pulse=128,roles=108,correction=108,release=64)
EXTRA=96
RUNTIME=('wm_commit','pi_commit','readout_commit','main3','entropy_calls',
         'pair_step','dir3_calls','joint_solve','drift_step')
SIZES=('pair_count','solve_rows','drift_n','dir3_valid','dir3_applied')
COLUMNS=('step','packet_start','cursor','group_refresh',*RUNTIME,*SIZES,
         'drift_d','gate_decision','gate_accept')

class Tick(NamedTuple):
    packet_start:int
    cursor:int
    refresh:int
    group:int
    frame:int
    fixed_gate:int

def tick(s):
    if not 1<=s<=TOTAL:raise ValueError(s)
    b,o=divmod(s-1,PACK)
    return Tick(b*PACK,(s-1)%16,int(o%8==0),o//8,o%8,int(s==1 or s%PACK==0))

def early(s,d,used):
    """A nonzero proposal can trigger one extra native comparison per packet.
    Step 1 owns the first extra slot even if identical candidates are deduplicated.
    """
    if not math.isfinite(d):raise ValueError(d)
    return int(not tick(s).fixed_gate and not used and abs(d)>.35)

def check(path,final=False):
    sums=Counter()
    n=0
    used=False
    with open(path,encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            n+=1
            t=tick(n)
            if t.packet_start==n-1:used=False
            d=float(r['drift_d'])
            extra=early(n,d,used)
            expected=dict(step=n,packet_start=t.packet_start,cursor=t.cursor,
                          group_refresh=t.refresh,gate_decision=t.fixed_gate+extra,
                          **dict.fromkeys(RUNTIME,1))
            for key,val in expected.items():
                if int(r[key])!=val:raise ValueError((n,key,r[key],val))
                if key not in ('step','packet_start','cursor'):sums[key]+=val
            pairs,rows,refs,valid,applied=(int(r[key]) for key in SIZES)
            if not (0<pairs<=8 and 0<rows<=32 and refs>0):
                raise ValueError(('invalid sample counts',n,pairs,rows,refs))
            if valid<0 or applied not in (0,1) or (applied and not valid):
                raise ValueError(('invalid deterministic gradient flags',n,valid,applied))
            sums['dir3_valid_steps']+=int(valid>0)
            sums['dir3_applied_steps']+=applied
            if extra or n==1:used=True
            if extra:sums['extra']+=1
            accept=int(r['gate_accept'])
            if accept not in (0,1) or accept>expected['gate_decision']:
                raise ValueError(('gate_accept',n))
            if accept and abs(d)<=.35:raise ValueError(('accepted zero shift',n))
            sums['accepted']+=accept
    if not n or (final and n!=TOTAL):raise ValueError(('committed',n))
    return dict(kind='logged events only',steps=n,counts=dict(sums),
                next_tick=tick(n+1)._asdict() if n<TOTAL else None)

def self_test():
    counts=Counter()
    last=None
    fixed=0
    extras=0
    for s in range(1,TOTAL+1):
        t=tick(s)
        if t.packet_start==s-1:used=False
        assert t.packet_start<s<=t.packet_start+PACK
        assert t.cursor==(s-1)%16 and t.group==(s-1)%1000//8 and t.frame==(s-1)%8
        if t.refresh:
            assert counts[t.packet_start]==t.group
            counts[t.packet_start]+=1
            last=s
        fixed+=t.fixed_gate
        if early(s,.36,used):
            extras+=1
            used=True
        if s==1:used=True
    assert len(counts)==350 and set(counts.values())=={125}
    assert sum(counts.values())==43750 and last==349993
    assert fixed==351 and extras==349
    assert not early(1002,.35,False) and early(1002,-.351,False)
    assert tick(1001).cursor==8 and tick(1009).cursor==0
    assert tick(D_END+1).refresh==1 and tick(D_END+1).packet_start==226000
    assert sum(BUDGET.values())==600 and TOTAL%16==0
    return dict(kind='schedule simulation only',per_step=TOTAL,packets=len(counts),
                refresh_count=sum(counts.values()),last_refresh=last,
                fixed_gate_decisions=fixed,max_extra_decisions=extras,
                max_gate_decisions=fixed+extras,per_packet_budget=sum(BUDGET.values()),
                extra_limit=EXTRA,last_tick=tick(TOTAL)._asdict(),
                examples={s:tick(s)._asdict() for s in [1,2,9,16,17,1000,1001,1009,D_END,D_END+1,330001,last,TOTAL]})

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--check')
    p.add_argument('--final',action='store_true')
    a=p.parse_args()
    if a.final and not a.check:p.error('--final needs --check')
    print(json.dumps(check(a.check,a.final) if a.check else self_test(),ensure_ascii=False,indent=2))
