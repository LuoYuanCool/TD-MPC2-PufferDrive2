"""Read-only monitor. Reads only progress and telemetry. Preserves the training process's random streams."""
import time, json, os, sys, subprocess
from pathlib import Path
from collections import Counter
j=Path('job')
def rd(p):
 return json.loads(p.read_text()) if p.exists() else {}
def last(p):
 with p.open('rb') as f:
    f.seek(max(0,os.fstat(f.fileno()).st_size-30000))
    for b in reversed(f.read().splitlines()):
        try:return json.loads(b)
        except ValueError:continue
def pulse():
 a=rd(j/'train.json');c=rd(j/'ck/latest.json');h=rd(j/'health.json')
 r=last(j/'logs/steps.jsonl')
 p=Path('/proc')/str(a['pid'])
 ev=h.get('dev',{})
 k=r['step'];v=(k-1)//1000*1000
 ts=[(u,(j/f'snap/{u}.pt').stat().st_mtime) for u in range(max(3000,v-5000),v+1,1000) if (j/f'snap/{u}.pt').is_file()]
 speed=round((ts[-1][0]-ts[0][0])/(ts[-1][1]-ts[0][1]),3) if len(ts)>1 else None
 state=rd(j/f'proof/step_{v+1}.json')
 m=rd(j/f'packet/{v}.json')
 return dict(local=time.strftime('%m-%d %H:%M:%S'),alive=(p/'cmdline').exists() and 'train30.py' in (p/'cmdline').read_text(),
   step=k,k=a['k'],age=round(time.time()-a['when']),stage=a['stage'],sps=round(a.get('sps',0),3),recent=speed,ck=c.get('k',0),
   stats=list(a.get('totals',{}).values()),eval=[ev.get('k'),ev.get('counts')],gpu=h.get('gpu'),free=h.get('gb'),
   graph=[r.get('wg'),r.get('ag')],stop=(j/'STOP').exists(),final=(j/'proof/final.json').exists(),
   cut=[round(state.get('cut_'+tag,0),8) for tag in ['p','z','repeat']],v=v,
   recent_pack=rd(j/'recent.json').get('k'),warnings=rd(j/'recent.json').get('warnings'),probe=h.get('roles',{}).get('sample'),packet=[m.get('center'),m.get('pairs'),m.get('valid3'),Counter(x['group'] for x in m.get('teach',[]))],
   probe_age=round(time.time()-h.get('timestamp',time.time())))
if __name__=='__main__':print(json.dumps(pulse(),separators=(',',':')))
