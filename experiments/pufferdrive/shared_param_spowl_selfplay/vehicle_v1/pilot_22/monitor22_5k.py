"""Read only completed 5k windows in the Pilot22 branch study."""
import csv,json,time,sys
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
root=Path(__file__).resolve().parent
bulk=root/'bulk'
hist=root.parent/'pilot_20'
out=root/'MONITOR_5K.md'
def read(p):
    with open(p) as f:return list(csv.DictReader(f))
def records(p,name):
    f=p/(name+'.jsonl')
    if f.exists():
        with f.open('rb') as fp:
            for line in fp:
                if line.endswith(b'\n'):yield json.loads(line)
def key(r):return int(r['map_id']),int(r['track_id'])
def folder(a):return (hist/'D' if a=='P20' else root/a)/'pilot_01/D/logs'
def steps(a):
    return [int(r['step']) for r in records(folder(a),'progress') if 100000<int(r['step'])<=140000]
def data(a):
    p=folder(a)
    return [(r['world_steps']-10000,r) for r in records(p,'episodes') if r['world_steps']>110000]
def stat(z):
    hit=sum(r['episode_cost']>0 for r in z)
    safe=sum(r['success'] and not r['episode_cost'] for r in z)
    return safe,hit,len(z)-safe-hit
def pct(c):return f'{c[0]/sum(c):.2%} ({c[0]}/{sum(c)})' if sum(c) else '—'
def report():
    ego={key(r) for r in read(root.parent/'manifests/train.csv') if r['is_sdc']=='True' and float(r['initial_distance'])>=2}
    near={key(r) for f in [root.parent/'pilot_10_diagnosis/training.csv',hist/'eval/rosters/dev.csv'] for r in read(f) if float(r['initial_distance'])<30 and abs(float(r['bearing_deg']))>=25}
    assert near<=ego
    now=datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y-%m-%d %H:%M:%S')
    lines=['# Pilot22 每 5k 步监测','',f'北京时间 {now} 更新。起点为 Pilot20-D 的 100k 检查点，U、F、E 先各跑到 120k，F 为同期对照。','',
      '在线窗口按轨迹结束步划分，扣除 10k 预热。主车为初距至少 2 米的 SDC，近距大角还要求初距小于 30 米、目标方位角绝对值至少 25°。安全到达要求无碰撞、无越界。P20 是同期 Pilot20-D，在线场景并非逐一配对。','',
      '| 终点 | 组别 | 全车安全到达 | 主车安全到达 | 近距大角主车 | 事故率 | 超时率 | 主车事故/超时数 | 平均回报 |','|---:|---|---:|---:|---:|---:|---:|---:|---:|']
    arms=['U','F','E','UE','P20']
    ends={a:steps(a) for a in arms}
    rows={a:data(a) for a in arms}
    feeds={a:list(records(folder(a),'feedback')) for a in arms}
    for k in sorted(set(sum((ends[a] for a in arms[:-1]),[]))):
        for a in arms:
            if k not in ends[a]:continue
            z=[r for t,r in rows[a] if k-5000<t<=k]
            assert len(z)==sum(r['new_vehicles'] for r in feeds[a] if k-5000<r['at']+15<=k)
            x=stat(z);e=stat([r for r in z if key(r) in ego]);n=stat([r for r in z if key(r) in near])
            lines.append(f'| {k//1000}k | {a} | {pct(x)} | {pct(e)} | {pct(n)} | {x[1]/len(z):.2%} | {x[2]/len(z):.2%} | {e[1]}/{e[2]} | {sum(r["ddr_v4_return"] for r in z)/len(z):.3f} |')
    lines+=['','## 固定评测','','raw 为当前检查点，param 为当前及之前两个间隔 10k 的检查点参数平均。每次使用同一批 768 个场景。','','| 节点 | 组别 | 模式 | 安全到达 | 碰撞 | 越界 | 超时 |','|---|---|---|---:|---:|---:|---:|']
    for k in range(100000,140001,10000):
        for a in arms:
            for mode in ['raw','param']:
                p=root/f'scores/dev/{a}/{mode}/{k}.csv'
                if a=='P20':p=hist/f'dev/D/{k}.csv' if mode=='raw' else root/f'scores/dev/D20/{mode}/{k}.csv'
                if a=='P20' and mode=='param':
                    rows=[r for r in read(root/'evidence/param20.csv') if int(r['k'])==k]
                    if not rows:continue
                else:
                    if not p.with_suffix('.json').exists():continue
                    rows=read(p)
                assert len(rows)==768 and {r['scenario_id'] for r in rows}=={r['scenario_id'] for r in read(hist/'dev/D/100000.csv')}
                c=[sum(int(r['y'])==i for r in rows) for i in range(4)]
                assert sum(c)==len(rows)
                lines.append(f'| {k//1000}k | {a} | {mode} | {pct(c)} | {c[1]} | {c[2]} | {c[3]} |')
    gate=root/'stage1_gate.json'
    if gate.exists():lines+=['','阶段判定 '+json.loads(gate.read_text())['status']]
    out.write_text('\n'.join(lines)+'\n')
if __name__=='__main__':report()
