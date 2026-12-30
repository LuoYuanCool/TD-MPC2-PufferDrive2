from pathlib import Path
from collections import Counter,defaultdict
import csv,json,time,sys,hashlib
from datetime import datetime
from zoneinfo import ZoneInfo
R=Path(__file__).resolve().parents[1]
J=R/'job'
H=R.parent/'pilot_29/job'
B=R.parent/'pilot_26/P26B'
out=R/'MONITOR_5K.md'
def j(p):return json.loads(p.read_text())
def read(p):
 with p.open() as f:return list(csv.DictReader(f))
def p(m,n):return f'{m/n:.2%}' if n else '—'
def key(r):return int(r['map_id']),int(r['track_id'])
def ck():
 f=J/'ck/latest.json'
 return j(f)['k'] if f.exists() else 0
def windows(f,limit,ego):
 d=defaultdict(Counter)
 if not f.exists():return d
 with f.open('rb') as fp:
  for line in fp:
   if not line.endswith(b'\n'):break
   r=json.loads(line);s=r['world_steps']-10000
   if not 0<s<=limit:continue
   a=d[((s-1)//5000+1)*5000]
   h=int(r['episode_cost']>0);ok=int(r['success'] and not h)
   a.update(n=1,g=ok,c=h,t=1-h-ok)
   if key(r) in ego:a.update(e=1,x=ok,y=h,z=1-h-ok)
 return d
def report(k):
 ego={key(r) for r in read(R.parent/'manifests/train.csv') if r['is_sdc']=='True' and float(r['initial_distance'])>=2}
 end=ck()//5000*5000
 a,b,c=[windows(f,n,ego) for f,n in [(J/'logs/episodes.jsonl',end),(H/'logs/episodes.jsonl',min(end,210000)),(B/'logs/episodes.jsonl',end)]]
 lines=['# Pilot30 每 5k 步监测','',datetime.now(ZoneInfo('Asia/Shanghai')).strftime('北京时间 %Y-%m-%d %H:%M:%S 更新。'),'','按已保存的正式训练步数统计，扣除 10k 预热。在线窗口按轨迹结束步划分，安全到达要求无事故，主车为初距至少 2 米的 SDC。在线轨迹未配对。T1 自 226225 步提前开始，225k–230k 窗口跨 D 和 T1 阶段。','','| 终点 | 全车安全到达 | 主车安全到达 | 事故率 | 超时率 | 主车事故/超时 | P29 全车 | P26B 全车 |','|---|---|---|---|---|---|---|---|']
 for i in range(5000,end+1,5000):
  r=a[i];v=b[i];w=c[i]
  line=f"| {i//1000}k | {p(r['g'],r['n'])} ({r['g']}/{r['n']}) | {p(r['x'],r['e'])} ({r['x']}/{r['e']}) | {p(r['c'],r['n'])} | {p(r['t'],r['n'])} | {r['y']}/{r['z']} | {p(v['g'],v['n'])} | {p(w['g'],w['n'])} |"
  lines.append(line)
  if i==k:print(line)
 lines+=['','## 固定 WOMD 开发集','','raw 为当前检查点，EMA 为指数移动平均权重。历史参照使用各自同期 raw。','','| 节点 | 模式 | 安全到达 | 碰撞 | 越界 | 超时 | P29 | P26B |','|---|---|---|---|---|---|---|---|']
 for i in sorted({0,1000,5000,*range(10000,350001,10000),*range(130000,160001,1000)}):
  for mode in ('raw','ema'):
   f=J/f'eval/dev_{i}_{mode}.json'
   if not f.exists():continue
   rows=read(f.with_suffix('.csv'));ids={key(x) for x in rows}
   g,h,o,t=j(f)['counts'];assert len(ids)==g+h+o+t==768
   prev=[]
   for q in [H/f'eval/dev_{i}_raw.csv',B/f'counts/dev/P26B/{i}.csv']:
    if not q.exists():prev.append('—');continue
    z=read(q);assert ids=={key(x) for x in z}
    prev.append(p(sum(x['y']=='0' for x in z),len(z)))
   line=f'| {i//1000}k | {mode} | {p(g,768)} ({g}/768) | {h} | {o} | {t} | '+' | '.join(prev)+' |'
   lines.append(line)
   if k-5000<i<=k:print(line)
 lines+=['','## 固定自博弈开发集','','| 节点 | 模式 | 安全到达 | 碰撞 | 越界 | 超时 |','|---|---|---|---|---|---|']
 for f in sorted((J/'eval').glob('self_dev_*.json')):
  m=j(f);g,h,o,t=m['counts']
  line=f"| {m['k']//1000}k | self {m['version']} | {p(g,768)} ({g}/768) | {h} | {o} | {t} |"
  lines.append(line)
  if m['k']==k:print(line)
 tmp=out.with_suffix('.tmp');tmp.write_text('\n'.join(lines)+'\n');tmp.replace(out)
if __name__=='__main__':report(int(sys.argv[1])*1000)
