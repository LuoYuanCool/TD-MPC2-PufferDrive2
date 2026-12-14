"""One single-GPU queue with separate evaluation processes."""
import subprocess
import sys
from pathlib import Path
from datetime import datetime

root=Path(__file__).resolve().parent

def run(*args):
    print(datetime.now(), *args,flush=True)
    subprocess.run([sys.executable,'-B','-u',*args],cwd=root,check=True)

if __name__=='__main__':
    if not (root/'reports/short_test.json').is_file():
        run('short_test.py')
    for group in 'REABC':
        flag=root/group/'logs/complete.json'
        if not flag.exists():
            run('train.py','--group',group)
        if not flag.exists():
            sys.exit('Paused after saving.')
    print(datetime.now(),'All 700000 updates completed',flush=True)
    run('finish.py')
