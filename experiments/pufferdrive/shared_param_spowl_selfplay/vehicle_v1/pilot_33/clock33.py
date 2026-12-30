"""Pilot33 commit clock. Standard library only, independent of model and simulator.
python clock33.py
python clock33.py --check committed.csv [--final]
Use committed rows only. Keys: step,packet_start,aux_due,aux_entered,wm_commit,
pi_commit,main3,entropy_calls. All but first two are PER-STEP integers (0 or 1).
A schedule check cannot establish sample quality, graph edges or gradient size.
"""
import argparse
import csv
import json
from collections import Counter
from typing import NamedTuple

TOTAL = 350000
PACK = 1000
D_END = 226224
BUDGET = dict(base=96, search=216, role_axis=72, response=128, handover=88)
FOLLOW = (1000, 3000, 10000, 30000)
SLOTS = dict(new=2, old=2, feedback=1, world=2)


class Tick(NamedTuple):
    packet_start: int
    batch_cursor: int
    aux_due: bool
    event_index: int  # zero-based in this packet, -1 if skipped


def tick(step):
    if not 1 <= step <= TOTAL:
        raise ValueError("expected formal step in 1..350000")
    k = step - 1
    start, off = divmod(k, PACK)
    due = off % 8 == 0
    return Tick(start * PACK, k % 16, due, off // 8 if due else -1)


def check(path, final=False):
    n = entered = 0
    with open(path, encoding='utf-8-sig', newline='') as stream:
        for n, row in enumerate(csv.DictReader(stream), 1):
            t = tick(n)
            expect = dict(step=n, packet_start=t.packet_start,
                          aux_due=int(t.aux_due), aux_entered=int(t.aux_due),
                          wm_commit=1, pi_commit=1, main3=1, entropy_calls=1)
            for key, value in expect.items():
                if int(row[key]) != value:
                    raise ValueError(f"row {n}, {key} expected {value}, saw {row[key]}")
            entered += int(row['aux_entered'])
    if not n or (final and n != TOTAL):
        raise ValueError(f"checkpoint has {n} committed steps")
    return dict(check='committed-clock-only', steps=n, aux_entered=entered,
                next_tick=tick(n+1)._asdict() if n < TOTAL else None)


def self_test():
    by_packet = Counter()
    due_visits = Counter()
    tail = 0
    last = None
    for s in range(1, TOTAL + 1):
        t = tick(s)
        assert t.packet_start < s <= t.packet_start + PACK
        assert t.aux_due == ((s-1) % 8 == 0)
        if t.aux_due:
            assert by_packet[t.packet_start] == t.event_index
            by_packet[t.packet_start] += 1
            last = s
        else:
            assert t.event_index == -1
    assert tick(1) == (0, 0, True, 0)
    assert tick(9) == (0, 8, True, 1)
    assert tick(1001) == (1000, 8, True, 0)
    assert tick(1009) == (1000, 0, True, 1)
    assert tick(D_END) == (226000, 15, False, -1)
    assert tick(D_END+1) == (226000, 0, True, 28)
    assert tick(330001) == (330000, 0, True, 0)
    assert tick(TOTAL) == (349000, 15, False, -1)
    assert len(by_packet) == 350 and set(by_packet.values()) == {125}
    assert sum(by_packet.values()) == 43750 and last == 349993
    assert sum(BUDGET.values()) == 600
    for k in by_packet:
        for gap in FOLLOW:
            if k+gap <= TOTAL:
                due_visits[k+gap] += 4
            else:
                tail += 4
    assert max(due_visits.values()) <= 16
    assert sum(due_visits.values())+tail == len(by_packet)*4*len(FOLLOW)
    return dict(check='schedule-only', total=TOTAL, packets=len(by_packet),
                events=sum(by_packet.values()), per_packet=125, last_aux=last,
                nominal_sim_budget=sum(BUDGET.values())*len(by_packet),
                max_followups_per_snapshot=max(due_visits.values()),
                capped_followups_after_end=tail,
                boundary_ticks={s:tick(s)._asdict() for s in (
                    1,9,16,1000,1001,1009,D_END,D_END+1,330001,last,TOTAL)})


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--check')
    p.add_argument('--final', action='store_true')
    args = p.parse_args()
    if args.final and not args.check:
        p.error('--final requires --check')
    print(json.dumps(check(args.check, args.final) if args.check else self_test(),
                     ensure_ascii=False, indent=2))
