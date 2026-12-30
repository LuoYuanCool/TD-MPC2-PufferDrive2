"""Pilot30 离线时钟、预算与提交覆盖检查。只用标准库，不加载任何模型或数据源。
python -B clock30.py --plan clock30_plan.csv
python -B clock30.py --check committed.csv --budget packets.csv [--final]
"""
import argparse
import csv
import math
from pathlib import Path

TOTAL = 350000
# 首选槽位，可在保持总预算和保护条件下回流。每个数是实际 rollout 条数。
BUDGET = dict(center=96, paired=96, discovery=168, restore=120,
              direction=48, verify=48, sentinel=24)


def require(ok, context):
    if not ok:
        raise ValueError(context)


def stage(s):
    return next(v for n, v in [(100000, "common"), (300000, "D"),
                (310000, "T1"), (330000, "R0"), (TOTAL, "R0-LR")] if s <= n)


def due(s):
    require(1 <= s <= TOTAL, s)
    r = (s - 1) % 8 == 0
    return ((s - 1) // 1000 * 1000, int(r), int((s - 1) % 16 == 0),
            int(r or s % 1000 == 0))


def make_plan():
    for k in range(0, TOTAL, 1000):
        clocks = [due(s) for s in range(k+1,k+1001)]
        require(all(c[0] == k for c in clocks), k)
        times = [[k+j for j,c in enumerate(clocks,1) if c[i]] for i in (1,2,3)]
        r, b, h = times
        yield dict(packet_start=k, stage=stage(k+1), first=k+1, last=k+1000,
                   response_due=len(r), behavior_due=len(b), segment_due=len(h),
                   response_first=r[0], response_last=r[-1],
                   behavior_first=b[0], behavior_last=b[-1],
                   segment_first=h[0], segment_last=h[-1], **BUDGET, cap=600)


def read(path):
    with Path(path).open(encoding="utf-8-sig",newline="") as f:
        yield from csv.DictReader(f)


def check(path, final):
    n = 0
    seen = {key:0 for key in ("response_applied","behavior_applied",
                              "segment_eligible","segment_applied","wm_extra_open")}
    last = longest = skips = zero_packet = 0
    for n,row in enumerate(read(path),1):
        sched = due(n)
        require(int(row["step"]) == n and int(row["base_applied"]) == 1, ("commit",n))
        require(tuple(int(row[i]) for i in ["packet_start","response_due",
                 "behavior_due","segment_due"]) == sched, ("clock",n))
        flags = [int(row[k]) for k in seen]
        require(set(flags) <= {0,1}, ("nonbinary",n))
        a,b,e,v,w = flags
        require(a<=sched[1] and b<=sched[2] and w<=v<=e<=sched[3], ("flags",n))
        if n==1:
            require(a and b and e and v, "missing verified first-step update")
        for k,z in zip(seen,flags):
            seen[k] += z
        if n%1000==1:
            effects=0
        if v:
            effects+=1
            for col in ("segment_grad","segment_delta","segment_action","segment_cross"):
                val=float(row[col])
                require(math.isfinite(val) and val>0, ("missing observed effect",n,col))
            longest=max(longest,n-last-1)
            last=n
        elif sched[3]:
            require(row.get("skip_reason","").strip(), ("unexplained skip",n))
            skips += 1
        if n%1000==0 and not effects:
            zero_packet+=1
            if zero_packet<=5:
                print("ALERT no segment effect in packet",n-1000)
    require(n>0 and (not final or n==TOTAL),("length",n))
    print("FULL" if n==TOTAL else "PREFIX",n,seen,"segment_skips",skips,
          "max_gap_steps",max(longest,n-last),"empty_packets",zero_packet)
    return n


def budget(path, n, final):
    count = total = 0
    for count,row in enumerate(read(path),1):
        k = (count-1)*1000
        require(k<TOTAL and int(row["packet_start"])==k,("packet",k))
        slots=[int(row[x]) for x in BUDGET]
        actual=int(row["total"])
        require(min(slots)>=0 and sum(slots)==actual and 0 < actual <= 600,("budget",k))
        total+=actual
    require(count>0 and (not final or count==350), ("packets",count))
    if n:
        require((n+999)//1000<=count<=min(350,n//1000+1), ("coverage",n,count))
    print("PACKETS",count,"rollouts",total)


if __name__ == "__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--plan")
    ap.add_argument("--check")
    ap.add_argument("--budget")
    ap.add_argument("--final",action="store_true")
    args=ap.parse_args()
    require(not args.final or (args.check and args.budget),"--final requires both actual tables")
    plan=list(make_plan())
    counts=[sum(x[t+"_due"] for x in plan) for t in ("response","behavior","segment")]
    require(len(plan)==350 and counts==[43750,21875,44100],"plan totals")
    require(sum(BUDGET.values())==600 and all(x["segment_due"]==126 for x in plan),"budget")
    require(due(1)==(0,1,1,1) and due(1000)==(0,0,0,1)
            and due(1001)==(1000,1,0,1) and due(1009)==(1000,1,1,1)
            and due(TOTAL)==(349000,0,0,1),"boundaries")
    print("PLAN ONLY",TOTAL,counts,"packets",len(plan),"cap",sum(BUDGET.values()))
    if args.plan:
        with Path(args.plan).open("w",encoding="utf-8-sig",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(plan[0]))
            writer.writeheader()
            writer.writerows(plan)
    n=check(args.check,args.final) if args.check else 0
    if args.budget:
        budget(args.budget,n,args.final)
    if args.check or args.budget:
        print("Schedule and required field checks only. Inspect skipped and gated effects separately.")
