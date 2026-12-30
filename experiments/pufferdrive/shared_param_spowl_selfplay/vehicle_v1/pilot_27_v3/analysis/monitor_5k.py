from pathlib import Path
import csv,json,time,sys
from collections import Counter
base=Path(__file__).resolve().parents[1]
job=base/'job'
def read(p):return json.loads(p.read_text())
def scan(a):
 z=[];s=0
 for i in range(1,129):
  d=job/a/f'{i:03}'
  if not (d/'done.json').exists():break
  r=read(d/'round.json')
  s+=sum(r['counts'].get(k,0) for k in ['anchor','explore','candidate'])
  z.append((s,r['selected']['pick'],r['zeros'],r['eval']))
 return z
def report(prev):
 lines=['# Pilot27 v3 每 5k 次训练仿真监测','','每组按 anchor、explore、candidate 的实际次数累加。跨过 5k 后按完整轮记录，排除评测与复核。origin 表示保留原策略。','','| 组别 | 节点 | 轮次 | 累计仿真 | 选择 | 连续未更新 |','|---|---|---|---|---|---|']
 ev=['','## 固定开发集（768 个场景）','','| 组别 | 轮次 | 安全到达 | 碰撞 | 越界 | 超时 |','|---|---|---|---|---|---|','| C0 | 0 | 663 | 67 | 18 | 20 |']
 for a,p in zip('AB',prev):
  z=scan(a);last=0
  for i,(s,pick,n,e) in enumerate(z,1):
   if 'dev' in e:ev.append(f'| {a} | {i} | '+' | '.join(map(str,e['dev']))+' |')
   if s//5000>last or i==128:
    l=f'| {a} | {str(s//5000*5)+"k" if i<128 else "终点"} | {i} | {s} | '+', '.join(y[1] for y in z[last_i if last else 0:i])+f' | {n} |'
    lines.append(l)
    if s//5000>p or (i==128 and p<43):print(l)
    last=s//5000;last_i=i
  print(a,len(z),z[-1][:3],Counter(v[1] for v in z),[v[3]['dev'] for v in z if 'dev' in v[3]][-1])
 (base/'MONITOR_5K.md').write_text('\n'.join(lines+ev)+'\n')
if __name__=='__main__':
 prev=list(map(int,sys.argv[1:]))
 for _ in range(75):
  if any(p<43 and ((job/a/'128/done.json').exists() or (job/a/f'{(5000*(p+1)+1663)//1664:03}/done.json').exists() and scan(a)[-1][0]//5000>p) for a,p in zip('AB',prev)) or (job/'STOP').exists():break
  time.sleep(3)
 report(prev)
if __name__=='__main__' and (job/'final/terminal.done').exists():
 def outcomes(name):
  with (job/'final'/(name+'.csv')).open() as f:
   return {(r['scenario_id'],r['track_id']):int(r.get('y',r.get('outcome'))) for r in csv.DictReader(f)}
 with (base/'MONITOR_5K.md').open('a') as f:
  print('\n## WOMD 终点评测\n\n以 C0 为起点，新增和丢失按场景配对。复现集 C0 采用实验核验过的 M_ema 历史结果。单种子。\n\n| 场景集 | 组别 | 安全到达 | 碰撞 | 越界 | 超时 | 新增 | 丢失 |\n|---|---|---|---|---|---|---|---|',file=f)
  for pool,ref,n in [('confirm','C0_confirm',512),('replication','M_ema',3072)]:
   c=outcomes(ref)
   for a in ['C0','A','B']:
    r=c if a=='C0' else outcomes(a+'_'+pool)
    assert r.keys()==c.keys() and len(c)==n
    t=Counter(r.values())
    print(f'| {pool} | {a} | {t[0]}/{n} ({t[0]/n:.2%}) | {t[1]} | {t[2]} | {t[3]} | {sum(r[i]==0 and c[i]!=0 for i in c)} | {sum(r[i]!=0 and c[i]==0 for i in c)} |',file=f)
