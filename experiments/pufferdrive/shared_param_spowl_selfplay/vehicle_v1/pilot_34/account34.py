"""Read-only health and coverage checks in a separate process. Never signals the run."""
from pathlib import Path
from collections import Counter
import subprocess,json,time,fcntl,os
J=Path('job');L=J/'logs'
def read(p):
    return json.loads(p.read_text()) if p.exists() else {}
def main():
    lock=(J/'account.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    seen=0;ev=0;notice=None
    def invoke(args):
        q=subprocess.run(['bash','cmd34.sh',*args],env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        if q.returncode:
            print(time.ctime(),args,q.stdout[-1800:],flush=True)
            return False
        print(time.ctime(),args,q.stdout[:450],flush=True)
        return True
    while not (J/'STOP').exists():
        try:
            ck=read(J/'ck/latest.json').get('k',0)//1000
            value=read(J/'eval.json')
            done=value.get('evaluated',0) if value.get('stage')!='complete' else 350
            if ck>seen and invoke(['audit34.py']) and invoke(['clock34.py','--check',str(L/'committed.csv')]):
                seen=ck
                with (L/'summary.jsonl').open() as f:
                    summaries=[json.loads(z) for z in f if z.endswith('\n')][:ck]
                if len(summaries)>1:
                    issues=[m for m in ('K_delta','main','F_pair_added','E_pair_added','dir3','response','new') if stalled(summaries[-2:],m)]
                    if issues:
                        notice=dict(k=ck*1000,issues=issues)
                        print('ATTENTION',notice,flush=True)
            if done>ev and (done<=5 or done//5>ev//5 or done==350) and invoke(['score34.py']):ev=done
            note=dict(time=time.ctime(),checked=seen*1000,scored=ev,attention=notice)
            path=J/'account.tmp';path.write_text(json.dumps(note));path.replace(J/'account.json')
            if seen==ev==350 and (J/'diagnosis/follow350.json').exists():
                if invoke(['score34.py']) and invoke(['clock34.py','--check',str(L/'committed.csv'),'--final']):break
        except Exception as e:print(time.ctime(),repr(e),flush=True)
        time.sleep(60)
def stalled(history,m):
    def fail(r):
        q=r['period']
        if m=='dir3':return q['dir3_valid_nonzero'] and not q['dir3_applied']
        if m in ('response','new'):return q[m+'_nz_nonzero'] and not q['E_'+m+'_added_nonzero']
        if m=='main':return not q['main_sum']
        if m=='K_delta':return q['K_rhs_nonzero'] and not q['K_delta_nonzero']
        return not q[m+'_nonzero']
    return all(fail(r) for r in history)
if __name__=='__main__':main()
