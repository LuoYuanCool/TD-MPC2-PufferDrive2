"""One GPU, serial training branches. A paused run stops the queue at its saved boundary."""
import sys,subprocess,fcntl,json
from pathlib import Path
from datetime import datetime
root=Path(__file__).resolve().parent
def run(*args):
    print(datetime.now(),*args,flush=True)
    subprocess.run([sys.executable,'-B','-u',*args],cwd=root,check=True)
if __name__=='__main__':
    lock=(root/'logs/pipeline.lock').open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if not (root/'reports/short_test.json').is_file():run('short_test.py')
    spec=json.loads((root/'configs/experiment.json').read_text())
    for g in spec['training_order']:
        flag=root/g/'logs/complete.json'
        if not flag.is_file():run('train.py','--group',g)
        if not flag.is_file():sys.exit('Paused at a complete checkpoint')
        assert json.loads(flag.read_text())['new_updates']==50000
    print(datetime.now(),'400000 updates complete')
