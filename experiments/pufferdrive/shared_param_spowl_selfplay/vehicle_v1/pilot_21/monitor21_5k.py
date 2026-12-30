"""Read only completed 5k windows in the Pilot21 branch study."""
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
def folder(a):return (hist/'D' if a=='P20' else bulk/a)/'pilot_01/D/logs'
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
    lines=['# Pilot21 每 5k 步监测','',f'北京时间 {now} 更新。起点为 Pilot20-D 的 100k 检查点，第一阶段计划至 140k。Old 等验证任务单独计数。','',
      '在线窗口按轨迹结束步划分，扣除 10k 预热。主车为初距至少 2 米的 SDC，近距大角还要求初距小于 30 米、目标方位角绝对值至少 25°。安全到达要求无碰撞、无越界。P20 是同期 Pilot20-D，在线场景并非逐一配对。','',
      '| 终点 | 组别 | 全车安全到达 | 主车安全到达 | 近距大角主车 | 事故率 | 超时率 | 主车事故/超时数 | 平均回报 |','|---:|---|---:|---:|---:|---:|---:|---:|---:|']
    arms=['A','D','P20']
    ends={a:steps(a) for a in arms}
    rows={a:data(a) for a in arms}
    feeds={a:list(records(folder(a),'feedback')) for a in arms}
    for k in sorted(set(ends['A']+ends['D'])):
        for a in arms:
            if k not in ends[a]:continue
            z=[r for t,r in rows[a] if k-5000<t<=k]
            assert len(z)==sum(r['new_vehicles'] for r in feeds[a] if k-5000<r['at']+15<=k)
            x=stat(z);e=stat([r for r in z if key(r) in ego]);n=stat([r for r in z if key(r) in near])
            lines.append(f'| {k//1000}k | {a} | {pct(x)} | {pct(e)} | {pct(n)} | {x[1]/len(z):.2%} | {x[2]/len(z):.2%} | {e[1]}/{e[2]} | {sum(r["ddr_v4_return"] for r in z)/len(z):.3f} |')
    lines.extend(['','## 固定开发集主车安全到达率','','每次使用同一批 768 个场景。缺失的结果显示为横线。','','| 节点 | A | D | Pilot20-D |','|---:|---:|---:|---:|'])
    for k in range(100000,140001,5000):
        vals=[]
        base=hist/f'dev/D/{k}.csv'
        for arm in arms:
            path=base if arm=='P20' else bulk/f'dev/{arm}/{k}.csv'
            if k==100000 and arm!='P20':path=bulk/'dev/Old/100000.csv'
            if not path.exists():vals.append('—');continue
            cases=read(path)
            assert len(cases)==768
            if base.exists():assert [r['scenario_id'] for r in cases]==[r['scenario_id'] for r in read(base)]
            count=sum(int(r['y'])==0 for r in cases)
            vals.append(pct((count,len(cases)-count)))
        if vals!=['—']*3:lines.append(f'| {k//1000}k 节点 | '+' | '.join(vals)+' |')
    gate=bulk/'src/vehicle_v1/pilot_21/stage1_gate.json'
    if gate.exists():
        g=json.loads(gate.read_text())
        lines.extend(['','## 第一阶段判定 '+g['decision'],'','110k、120k、130k、140k 对同一批 768 个场景重复评测。仅包含一个训练种子。','','| 组别 | 安全到达 | 碰撞 | 越界 | 超时 |','|---|---:|---:|---:|---:|'])
        for a in ('D20','A','D'):
            counts=[sum(json.loads((bulk/f'dev/{a}/{k}000.json').read_text())['counts'][i] for k in (110,120,130,140)) for i in range(4)]
            lines.append(f'| {"Pilot20-D" if a=="D20" else a} | {pct(counts)} | {counts[1]} | {counts[2]} | {counts[3]} |')
        for a,r in g['dev_diff'].items():
            v,l,h=r['success']
            lines.extend(['',f'D 相对 {"Pilot20-D" if a=="D20" else a} 的安全到达率差值为 {v:.2f} 个百分点，按场景配对重采样的 95% 置信区间为 [{l:.2f}, {h:.2f}] 个百分点。'])
    tmp=out.with_suffix('.tmp')
    tmp.write_text('\n'.join(lines)+'\n')
    tmp.replace(out)
    print(now,ends,flush=True)
if __name__=='__main__':report()
