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
            refresh=['--replay'] if '--replay' in sys.argv else []
            for script in ['environment_check.py','replay_check.py','verify_packing.py']:
                target=OUT/('environment_summary.csv' if script.startswith('environment') else 'replay_check.csv' if script.startswith('replay') else 'packed.csv')
                deps=([OUT/q for q in ('diagnostic_build.py','edge.h','motion.h','census.h','absence.h')] if script.startswith('environment') else [])
                if refresh or not target.exists() or (script.startswith('replay') and 'bad_life_counter' not in pd.read_csv(target,nrows=0)) or any(path.stat().st_mtime>target.stat().st_mtime for path in [OUT/script,*deps]) or set(pd.read_csv(target).group)!=set(current):
                    subprocess.run([sys.executable,'-B','-u',str(OUT/script),*refresh],check=True)
                if next_job():break
            if next_job():continue
            from report_m4 import publish
            publish(current)
            from verify_delivery import verify
            verify(current)
        if not next_job():break
    print('finished',datetime.now().astimezone().isoformat(),groups())
