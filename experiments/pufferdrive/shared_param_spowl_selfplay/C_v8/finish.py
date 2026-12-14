"""Only the frozen evaluations, analyses and report. Safe to call after 700K updates."""
from pathlib import Path
import json
from pipeline import run,root

def finish():
    total=sum(json.loads((root/g/'logs/complete.json').read_text())['new_updates'] for g in 'REABC')
    if total!=700000:
        raise ValueError(f'Unexpected number of completed updates: {total}')
    run('evaluate_extra.py','--group','all')
    run('analysis_cv8.py')
    run('telemetry_cv8.py')
    run('interventions.py','--stage','c')
    run('intervention_stats.py')
    run('t7.py','--group','all')
    run('t7_analysis.py')
    run('analysis_t123.py')
    run('report_cv8.py')
    print('C_v8 report completed.',flush=True)

if __name__=='__main__':
    finish()
