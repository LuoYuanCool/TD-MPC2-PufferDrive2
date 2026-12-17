from rollout import *
from datetime import datetime

def next_job():
    current=groups()
    assert all(g in current for g in CANDIDATES[:4])
    for c in COHORTS:
        for g in current:
            if not (dest(g,c)/'complete.json').exists():return g,c

if __name__=='__main__':
    setup()
    from stats_m4 import analyze
    if '--replay' in sys.argv:
        for c in COHORTS:
            for g in groups():evaluate(g,c)
    while True:
        while (job:=next_job()):
            evaluate(*job)
        current=groups()
        if next_job():continue
        print('rollouts complete',current,datetime.now().astimezone().isoformat())
        if '--collect-only' in sys.argv:break
        if '--report-only' not in sys.argv or not (OUT/'paired.csv').exists() or set(pd.read_csv(OUT/'paired.csv').group)!=set(current):
            analyze(current)
        if next_job():continue
        if '--stats-only' not in sys.argv:
            from report_m4 import publish
            publish(current)
        if not next_job():break
    print('finished',datetime.now().astimezone().isoformat(),groups())
