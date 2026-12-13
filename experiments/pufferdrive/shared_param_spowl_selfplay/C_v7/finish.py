"""Re-use completed results and regenerate analysis after the final S evaluation."""
from mechanisms import execute

if __name__=='__main__':
    execute('mechanisms.py')
    execute('analysis_cv7.py')
    execute('telemetry_cv7.py')
    execute('figures_cv7.py')
    execute('report_cv7.py')
