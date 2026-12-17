"""Coalesce CPU work outside the optimizer, keeping the evaluation marker as the commit point."""
from pathlib import Path
from datetime import datetime
import fcntl,subprocess,sys
root=Path(__file__).resolve().parent
def refresh(step):
    def run(script):
        print(datetime.now().astimezone().isoformat(timespec='seconds'),step,script,flush=True)
        subprocess.run([sys.executable,'-B','-u',script],cwd=root,check=True)
    with (root/'reports/post.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        run('status.py')
        if step in ('0','5000','100000','finish'):run('alignment.py')
        run('results.py')
        run('status.py')
        if step in ('100000','200000','300000','finish'):
            run('common_states.py')
            run('status.py')
if __name__=='__main__':refresh(sys.argv[1])
