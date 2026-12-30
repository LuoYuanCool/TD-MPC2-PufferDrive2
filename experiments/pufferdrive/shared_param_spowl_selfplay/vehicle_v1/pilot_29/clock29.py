"""Pilot29 plan only. No model, training data, or training launch.
Run 'python -B clock29.py' for the expected packet table.
Optional '--check committed.csv' validates global clocks in an exported log.
Expected CSV columns are step, base_applied, response_due, behavior_due,
packet_start, response_pairs. Flags are 0/1. A clock match does not prove learning.
"""
import argparse
import csv
from pathlib import Path

TOTAL = 350000
STAGES = ((100000, "common"), (300000, "D"), (310000, "T1"),
          (330000, "R0"), (350000, "R0-LR"))

def stage(s):
    return next(name for last,name in STAGES if s<=last)

def expected(s):
    assert 1 <= s <= TOTAL
    return (s-1)//1000*1000, int((s-1)%8==0), int((s-1)%16==0)

def generate():
    for k in range(0,TOTAL,1000):
        r = [s for s in range(k+1,k+1001) if expected(s)[1]]
        b = [s for s in range(k+1,k+1001) if expected(s)[2]]
        assert stage(k+1)==stage(k+1000)
        assert r[0] == k+1 and len(r)==125
        assert (b[0]-k,len(b)) == ((1,63) if k%16==0 else (9,62))
        yield dict(packet_start=k,stage=stage(k+1),first_step=k+1,last_step=k+1000,
                   response_first=r[0],response_last=r[-1],response_due=len(r),
                   behavior_first=b[0],behavior_last=b[-1],behavior_due=len(b),
                   maximum_pair_draws=2*len(r),maximum_aux_rollouts=600)

def check(file):
    # Check the valid, de-duplicated commit stream. Partial logs are allowed.
    s=nr=nb=used=0
    with Path(file).open(encoding='utf-8-sig',newline='') as f:
        for s,row in enumerate(csv.DictReader(f),start=1):
            assert s<=TOTAL and int(row['step'])==s and int(row['base_applied'])==1,(s,row.get('step'))
            packet,r,b=expected(s)
            assert tuple(int(row[k]) for k in ('packet_start','response_due','behavior_due'))==(packet,r,b),s
            n=int(row['response_pairs'])
            assert 0<=n<=2*r,s
            nr+=r
            nb+=b
            used+=n
    assert s>0
    print('CHECK', 'FULL' if s==TOTAL else 'PREFIX',s, 'response due',nr,
          'behavior due',nb, 'pairs used',used,'clocks only')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',type=Path)
    parser.add_argument('--write-plan',type=Path)
    args=parser.parse_args()
    rows=list(generate())
    assert len(rows)==350
    assert sum(x['response_due'] for x in rows)==43750
    assert sum(x['behavior_due'] for x in rows)==21875
    assert rows[1]['behavior_first']==1009
    assert rows[-1]['response_last']==349993 and rows[-1]['behavior_last']==349985
    assert expected(350000)==(349000,0,0)
    print('PLAN ONLY: 350 packets; 350000 base; 43750 response due; 21875 behavior due.')
    for i in (0,1,99,100,299,300,309,310,329,330,349):
        x=rows[i]
        print(x['stage'],x['packet_start'],x['response_first'],x['behavior_first'])
    if args.write_plan:
        with args.write_plan.open('w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    if args.check:check(args.check)
