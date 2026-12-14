"""Serial online budget. Forking and resume share the same entry point."""
import subprocess, sys, fcntl
from pathlib import Path
from datetime import datetime
root=Path(__file__).resolve().parent
def run(*args):
    print(datetime.now(),*args,flush=True)
    subprocess.run([sys.executable,'-B','-u',*args],cwd=root,check=True)
if __name__=='__main__':
    lock=(root/'logs/pipeline.lock').open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if not (root/'reports/initialization.json').exists():run('initialize.py')
    if not (root/'reports/short_test.json').exists():run('short_test.py')
    for group in 'ABCD':
        flag=root/group/'logs/complete.json'
        if not flag.exists():run('train.py','--group',group)
        if not flag.exists():sys.exit('Paused with full state.')
    print(datetime.now(),'400000 online updates complete.',flush=True)
