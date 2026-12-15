"""One serial GPU queue. Resume from complete vector boundaries; never replay finished branches."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime
root=Path(__file__).resolve().parent

def run(*args):
    print(datetime.now().astimezone().isoformat(timespec='seconds'),*args,flush=True)
    subprocess.run([sys.executable,'-B','-u',*args],cwd=root,check=True)

def main():
    lock=(root/'logs/pipeline.lock').open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    spec=json.loads((root/'configs/experiment.json').read_text())
    if not (root/'reports/initial_readout.json').is_file() or not (root/'artifacts/initial_readout.pt').is_file():
        run('readout.py')
    if not (root/'reports/short_test.json').is_file():
        run('short_test.py')
    if not (root/'shared/evaluations/250000/default_actor.json').exists():
        run('evaluate.py','--group','shared','--step','250000')
    for g in spec['training_order']:
        flag=root/g/'logs/complete.json'
        if not flag.is_file():
            run('train.py','--group',g)
        if not flag.is_file():
            sys.exit(f'{g} paused on a vector boundary')
        total=json.loads(flag.read_text())
        assert total['new_updates']==50000 and total['gradient_updates']==300000
        assert total['readout_updates']==(0 if g=='R' else 50000)
    print('250000 online updates complete',flush=True)
    if not (root/'analysis/driving_timing.json').is_file():
        run('driving.py')
    run('report.py')

if __name__=='__main__':
    main()
