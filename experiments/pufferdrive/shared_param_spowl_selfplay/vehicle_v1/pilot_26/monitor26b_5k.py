import csv,json,time,sys
from pathlib import Path
from collections import defaultdict,Counter
from datetime import datetime
from zoneinfo import ZoneInfo
root=Path(__file__).resolve().parent
b=root/'P26B'
hist=root.parent/'pilot_20'
out=root/'MONITOR_5K.md'
def j(p):return json.loads(p.read_text())
def read(p):
 with p.open() as f:return list(csv.DictReader(f))
def state():return j(b/'heartbeat.json')['s']
def fixed():return sorted((int(p.stem),p) for d in ['counts','extra'] for p in (b/d/'dev/P26B').glob('*.json'))
def key(r):return int(r['map_id']),int(r['track_id'])
def pct(m,n):return f'{m/n:.2%}' if n else '—'
def stats(paths,limit,ego):
 d=defaultdict(Counter)
 for path in paths:
  with path.open('rb') as f:
   for line in f:
    if not line.endswith(b'\n'):break
    r=json.loads(line);s=r['world_steps']-10000
    if s<=0 or s>limit:continue
    a=d[((s-1)//5000+1)*5000]
    h=int(r['episode_cost']>0);ok=int(r['success'] and not h)
    a.update(n=1,ok=ok,h=h,t=1-h-ok)
    if key(r) in ego:a.update(e=1,g=ok,c=h,x=1-h-ok)
 return d
def report():
 end=state()//5000*5000
 ego={key(r) for r in read(root.parent/'manifests/train.csv') if r['is_sdc']=='True' and float(r['initial_distance'])>=2}
 z=stats([b/'logs/episodes.jsonl'],end,ego)
 ref=stats([hist/'D/pilot_01'/a/'logs/episodes.jsonl' for a in ('common','D')],min(end,140000),ego)
 lines=['# Pilot26-B 每 5k 步监测','',datetime.now(ZoneInfo('Asia/Shanghai')).strftime('北京时间 %Y-%m-%d %H:%M:%S 更新。'),'','按轨迹结束步划分在线窗口，扣除 10k 预热。安全到达要求无碰撞、无越界。主车为初距至少 2 米的 SDC。历史参照为 Pilot20-D，在线轨迹未配对。','','| 终点 | 全车安全到达 | 主车安全到达 | 事故率 | 超时率 | 主车事故/超时 | 历史全车 | 历史主车 |','|---|---|---|---|---|---|---|---|']
 for k in range(5000,end+1,5000):
  r=z[k];q=ref[k]
  lines.append(f"| {k//1000}k | {pct(r['ok'],r['n'])} ({r['ok']}/{r['n']}) | {pct(r['g'],r['e'])} ({r['g']}/{r['e']}) | {pct(r['h'],r['n'])} | {pct(r['t'],r['n'])} | {r['c']}/{r['x']} | {pct(q['ok'],q['n'])} | {pct(q['g'],q['e'])} |")
 lines+=['','## 固定 WOMD 开发集，当前检查点','','| 节点 | 安全到达 | 碰撞 | 越界 | 超时 | 历史安全到达 |','|---|---|---|---|---|---|']
 for k,p in fixed():
  c,h,o,t=j(p)['y'];assert c+h+o+t==768
  f=hist/f'dev/D/{k}.csv';prev='—'
  if f.exists():
   old=read(f)
   assert {r['scenario_id'] for r in old}=={r['scenario_id'] for r in read(p.with_suffix('.csv'))}
   prev=pct(sum(r['y']=='0' for r in old),768)
  lines.append(f'| {k//1000}k 固定 | {pct(c,768)} ({c}/768) | {h} | {o} | {t} | {prev} |')
 for pool in ('diagnostic','confirm'):
  for p in sorted((b/'counts'/pool/'P26B').glob('*.json'),key=lambda f:int(f.stem)):
   c,h,o,t=j(p)['y']
   lines.append(f'| {int(p.stem)//1000}k {pool} | {pct(c,c+h+o+t)} ({c}/{c+h+o+t}) | {h} | {o} | {t} | — |')
 out.write_text('\n'.join(lines)+'\n')
if __name__=='__main__':report()

def terminal():
 import hashlib
 if not (b/'proof/terminal.done').exists():return
 sections=['','## 350k 正式评测','','同一随机种子。每个场景统计主车首次终止结果。各场景集分别报告，未合并。EMA 为指数移动平均权重。','','| 场景集 | WOMD 原始 | WOMD EMA | 自博弈原始 | 自博弈 EMA |','|---|---|---|---|---|']
 details=['','| 场景集 | 交通 | 权重 | 安全到达 | 碰撞 | 越界 | 超时 |','|---|---|---|---:|---:|---:|---:|']
 for split,n in j(root/'contract.json')['official']['sizes'].items():
  values=[];ids=None
  for traffic in ['womd','self']:
   for mode in ['raw','ema']:
    p=b/f'eval/official/{split}/{traffic}/{mode}.csv'
    m=j(p.with_suffix('.json'));rows=read(p)
    assert hashlib.sha256(p.read_bytes()).hexdigest()==m['output']
    cases=[r['scenario_id'] for r in rows]
    if ids is None:ids=cases
    assert ids==cases and len(rows)==n
    counts=[sum(int(r['outcome'])==i for r in rows) for i in range(4)]
    assert counts==m['counts'] and sum(counts)==n
    values.append(pct(counts[0],n))
    details.append('| '+' | '.join([split,traffic,mode,*map(str,counts)])+' |')
  sections.append('| '+' | '.join([split+' ('+str(n)+')',*values])+' |')
 with out.open('a') as f:f.write('\n'.join(sections+details)+'\n')
if __name__=='__main__':terminal()
