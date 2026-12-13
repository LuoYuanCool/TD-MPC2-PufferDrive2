"""One serial training process and a separate low-duty mechanism/analysis worker."""
from pathlib import Path
import os
import subprocess
import sys
from datetime import datetime

ROOT = Path(__file__).resolve().parent
py=[sys.executable,'-B','-u']

def main():
    if not (ROOT/'reports/short_test.json').is_file():
        subprocess.run(py+['test_model.py'],check=True)
    for group in 'DCBARS':
        done=ROOT/group/'logs/complete.json'
        if not done.exists():
            print(datetime.now(),group,'start',flush=True)
            subprocess.run(py+['train.py','--group',group],check=True)
            if not done.exists():
                print('Paused',group,flush=True)
                return
    print(datetime.now(),'All six training groups complete',flush=True)
    subprocess.run(py+['finish.py'],check=True)

if __name__=='__main__':
    main()
