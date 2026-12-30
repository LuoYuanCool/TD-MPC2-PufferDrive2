"""One lightweight read of trainer, complete 1k clocks and completed all-car evaluations."""
import json,os,time,shutil,subprocess
from pathlib import Path
def val(p):
    return json.loads(p.read_text()) if p.is_file() else {}
def live(p):
    return p and Path('/proc',str(p)).is_dir()
def status():
    now=time.time()
    result={'when':time.strftime('%F %T'),'free_GB':int(shutil.disk_usage('job').free/1e9)}
    for a in ('D','B'):
        j=Path('job')/a
        ck=val(j/'ck/latest.json')
        t=val(j/'train.json')
        ev=val(j/'eval.json')
        summaries=j/'logs/summary.jsonl'
        sums=[json.loads(x) for x in summaries.read_text().splitlines()] if summaries.exists() else []
        scores=[val(f) for f in sorted((Path('eval_all')/a).glob('*.json'),key=lambda p:int(p.stem))]
        light={key:t[key] for key in ['k','stage','pid','sps','eta_h','vram','totals'] if key in t}
        if light['k']==0 and not live(t.get('pid')): light['stage']='queued'
        if sums:
            z=sums[-1]
            light.update(summary=z,clock={n:sum(x.get(n,0) for x in sums) for n in ['entropy_calls','response_due','response_slots','response_pairs','h3','level_h1','level_h3','level_slots','level_nonzero','level_capped','level_net_nonzero']})
            if len(sums)>=2:light['recent_sps']=round((z['k']-sums[max(-11,-len(sums))]['k'])/(z['when']-sums[max(-11,-len(sums))]['when']),3)
        light.update(alive=bool(live(t.get('pid'))),age=int(now-t.get('when',now)),ck=ck.get('k'),cursor=ck.get('cursor'),stop=(j/'STOP').exists(),final=(j/'proof/final.json').is_file(),eval_k=ev.get('k'),eval_status=ev.get('stage'),evals=len(scores),last=scores[-1] if scores else {})
        result[a]=light
    for key,f in [('serial','serial.pid'),('evaluating','eval_pid')]:
        p=Path('job')/f
        result[key]=bool(p.is_file() and live(int(p.read_text())))
    return result
if __name__=='__main__':
    print(json.dumps(status()))
