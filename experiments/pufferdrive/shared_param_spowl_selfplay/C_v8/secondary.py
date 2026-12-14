"""Isolated holdouts and frozen gradient probes while the next branch trains."""
from pathlib import Path
import subprocess
import sys
import time

root=Path(__file__).resolve().parent

def run(*args):
    print('Extra evaluation:', *args,flush=True)
    subprocess.run([sys.executable,'-B','-u',*args],cwd=root,check=True)

if __name__=='__main__':
    for g in 'REAB':
        while not (root/g/'logs/complete.json').is_file():
            time.sleep(45)
        run('evaluate_extra.py','--group',g)
        run('t7.py','--group',g)
        run('analysis_cv8.py','--partial')
