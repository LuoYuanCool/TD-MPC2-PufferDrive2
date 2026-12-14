"""Read-only progress for the C_v8 training and analysis queue."""
import argparse
import json
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
log = ROOT/'logs/run.log'

def tail(p,n=2):
    return p.read_text().splitlines()[-n:] if p.is_file() else []

def display():
    total = 0
    print(datetime.now().astimezone().isoformat(timespec='seconds'))
    for g in 'REABC':
        p = ROOT/g
        history = [json.loads(s) for s in tail(p/'logs/training.jsonl',6) if s.endswith('}')]
        if not history:
            continue
        a,b=history[0],history[-1]
        rate=(b['gradient_updates']-a['gradient_updates'])/max(.001,b['train_seconds']-a['train_seconds'])
        total+=b['new_updates']
        print(f"{g} {b['gradient_updates']:,} (+{b['new_updates']:,}) {rate:.2f} updates/s, supervised {b['supervision'].get('supervised_vehicles',0)}",
              'complete' if (p/'logs/complete.json').is_file() else '')
        evals=sorted((p/'evaluations').glob('*/default_actor.json'),key=lambda f:int(f.parent.name))
        for f in evals[-2:]:
            v=json.loads(f.read_text())
            r=v['all_agents']
            print(' ',f.parent.name,'safe,goal,col,off,timeout',*(r[k] for k in ('n_safe_success','n_reached','n_collision','n_offroad','n_timeout')),
                  'outside',v['target_outside']['n_safe_success'])
    print(f'{total:,}/700,000 in 2K logs')
    for path in (log, ROOT/'logs/interventions.log'):
        print(*tail(path),sep='\n')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--wait-for')
    parser.add_argument('--timeout',type=int,default=2400)
    args=parser.parse_args()
    if args.wait_for:
        start=time.monotonic()
        while not (ROOT/args.wait_for).exists() and time.monotonic()-start<args.timeout:
            if time.time()-log.stat().st_mtime>600 or any('CalledProcessError' in s for s in tail(log,5)):break
            if 'Error' in ''.join(tail(ROOT/'logs/interventions.log',2)): break
            time.sleep(30)
    display()
