"""Independent worker for the two historical cross-plays, held-out fleets and paired action probes."""
import fcntl
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime

ROOT=Path(__file__).resolve().parent


def execute(script,*args):
    print(datetime.now(),script,*args,flush=True)
    subprocess.run([sys.executable,'-B','-u',script,*map(str,args)],cwd=ROOT,check=True)


def evaluate(g,k,cohort):
    path=ROOT/g/'evaluations' if cohort=='fixed' else ROOT/cohort/g
    if not (path/str(k)/'default_actor.json').exists():
        execute('evaluate.py','--group',g,'--step',k,'--cohort',cohort)


def run():
    for g,k in [('cross100_200',100000),('cross200_100',200000)]:
        evaluate(g,k,'fixed')
    for co in ('independent','fresh'):
        evaluate('Global',100000,co)
        if co=='fresh':
            evaluate('Global',200000,co)
            evaluate('PPO',200000,co)
    for group in 'DC':
        for k in (200000,300000):
            while not (ROOT/group/'evaluations'/str(k)/'default_actor.json').exists():
                time.sleep(60)
            for co in ('independent','fresh'):
                evaluate(group,k,co)
            if group=='C' and not (ROOT/'analysis/ranking'/str(k)/'summary.json').exists():
                execute('ranking.py','--step',k)
    if not (ROOT/'reports/calibration.md').exists():
        execute('calibration.py')
    print(datetime.now(),'Mechanisms and held-out cohorts complete',flush=True)

if __name__=='__main__':
    with (ROOT/'logs/mechanisms.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        run()
