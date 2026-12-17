"""Publish the live summary and integrated Chinese report from committed records."""
import os,json,csv,fcntl,re,subprocess,sys
from datetime import datetime,timedelta
from statistics import median
from pathlib import Path
root=Path(__file__).resolve().parent
old=root.parent/'C_v12'
logs=root/'logs'
order=json.loads((root/'configs/experiment.json').read_text())['training_order']
keys=('safe_success','incident','dnf')
arms={'13D-12D':'新 D−旧 D','13B-12B':'新 B−旧 B','13D-13B':'新 D−新 B','interaction':'交互'}
def read(p):
    return json.loads(p.read_text()) if p.is_file() else {}
def text(f):
    p=root/f
    return p.read_text().strip() if p.exists() else ''
def save(f,rows):
    p=root/f
    tmp=p.with_suffix(f'.{os.getpid()}.tmp')
    tmp.write_text('\n'.join(rows)+'\n')
    tmp.replace(p)
def table(f):
    if (root/f).is_file():
        with (root/f).open() as h:yield from csv.DictReader(h)
def records(p):
    if p.is_file():
        with p.open() as f:
            for line in f:
                if line.endswith('\n'):yield json.loads(line)
def first(f):
    return next((s for s in text(f).splitlines() if s.strip() and not s.startswith('#')),'待完成')
def number(v,fmt='.2%'):
    return format(float(v),fmt) if v and v!='NA' else 'NA'
def ci(r,k):
    return '{} [{}, {}]'.format(*(number(r.get(k+'_'+j),'+.2f') for j in ['delta','low','high']))
def allcars(r):
    return r['cohort']=='fixed' and r['band']=='all' and r['scope']=='all_agents'
def last_log(base,g):
    p=base/'logs/pipeline.log'
    speed=0
    if p.exists():
        with p.open('rb') as f:
            f.seek(max(0,f.seek(0,2)-32768))
            for line in reversed(f.read().decode(errors='replace').splitlines()):
                m=re.match(rf'{g} ([0-9,]+)/300,000, ([.0-9]+) updates/s',line)
                if m:return int(m[1].replace(',','')),float(m[2])
                if line.startswith(g+' restored ') or line.startswith(g+' warmup '):break
    return 0,speed
def progress(base,g):
    end=read(base/g/'logs/complete.json')
    if end:return end['gradient_updates'],end['wall_seconds'],True,None
    b=read(base/g/'logs/last_boundary.json')
    last,speed=last_log(base,g)
    r=next(reversed(list(records(base/g/'logs/training.jsonl'))),{})
    return max(last,r.get('gradient_updates',0),b.get('step',0)),b.get('wall',0.),False,speed
def estimate(s,rows,now):
    pending=s['cv12']['pending']
    timings={g:read(old/g/'logs/complete.json').get('wall_seconds') for g in ['R1',*order]}
    def length(g):
        return median([v for h,v in timings.items() if h[0]==g[0] and v])
    rem=0
    factor=1.
    for i,g in enumerate(pending):
        t,_,_,speed=progress(old,g)
        b=read(old/g/'logs/last_boundary.json')
        if not i and b.get('step',0)>=50000:
            factor=max(1.,b['wall']*300000/(b['step']*min(v for h,v in timings.items() if h[0]==g[0] and v)))
        rem+=(300000-t)/speed*1.18 if speed else length(g)*(1-t/300000)
    ours=[]
    sample=[]
    for g,(t,wall,done,speed) in rows.items():
        b=read(root/g/'logs/last_boundary.json')
        if done or b.get('step',0)>=50000:sample.append((g,wall*300000/b.get('step',300000)))
        typical=[v for h,v in sample if h[0]==g[0]] or [v for h,v in sample] or [min(v for h,v in timings.items() if h[0]==g[0] and v)]
        ours.append(median(typical)*(1-t/300000))
    slower=sum(max(0.,factor*min(v for h,v in timings.items() if h[0]==g[0] and v)-length(g)) for g in pending[1:])
    def eta(x):
        return (now+timedelta(seconds=x)).strftime('%m月%d日 %H时%M分')
    if (root/'reports/finished.json').exists():return '正式训练、评估与复核已完成。'
    firstpair=('Seed 1 两组均已完成。' if not sum(ours[:2]) else f'预计 Seed 1 两组在 {eta(rem+sum(ours[:2]))} 左右完成。')
    extra=(f'若 C_v12 后续组持续受到当前组同等比例的减速，预计还要多等 {slower/3600:.1f} 小时，六组完成时间将推至 {eta(rem+sum(ours)+slower)} 左右。' if slower>1800 else '')
    return (f'估计 C_v12 还需 {rem/3600:.1f} 小时，新队列计算还需 {sum(ours)/3600:.1f} 小时。'+firstpair+
            f'六组预计在 {eta(rem+sum(ours))} 左右完成。按当前速度和同类历史用时估计，新队列开始前参考旧版同类最快墙钟。{extra}额外占卡、故障或停机时间未知。')
def old_reference(curves):
    end={r['model']:r for r in curves if r['experiment']=='C_v12' and r['step']=='300000'}
    rows=[]
    for k in '123':
        if 'D'+k not in end or 'B'+k not in end:continue
        d,b=end['D'+k],end['B'+k]
        diff=[int(d['n_'+v])-int(b['n_'+v]) for v in keys]
        assert sum(diff)==0
        rows.append(f'| {k} | '+ ' | '.join(' / '.join(r['n_'+v] for v in keys) for r in [d,b])+' | '+' / '.join(f'{v:+d}' for v in diff)+' |')
    if not rows:return []
    return ['### 旧版固定集 300K 基线','',
            '按无事故到达、事故、无事故超时依次列出车辆数。仅展示已完成的同种子对照，不用于挑选新实验。','',
            '| Seed | 旧 D | 旧 B | 旧 D−旧 B |','|---|---:|---:|---:|',*rows,'']

def seed_one(curves,pairs):
    data={(r['arm'],int(r['step'])):r for r in curves if r['seed']=='1'}
    names={'12B':'旧 B','12D':'旧 D','13B':'新 B','13D':'新 D'}
    common=sorted(set.intersection(*({k for a,k in data if a==g} for g in names)))
    if not common:return ['Seed 1 四格尚无共同节点。']
    step=common[-1]
    out=[f'**Seed 1 四格{"初报" if step==300000 else "阶段对照"}**　共同节点 {step//1000}K，固定集 1,802 辆车。','',
        '| 组 | 无事故到达 | 事故 | 无事故超时 | 长途无事故到达 |','|---|---:|---:|---:|---:|']
    for a,n in names.items():
        r=data[a,step]
        out.append('| '+n+' | '+' | '.join(f"{r['n_'+k]} ({number(r[k+'_rate'])})" for k in keys)+f" | {r['n_long_safe']}/272 |")
    if step==300000:
        q={r['comparison']:r for r in pairs if r['kind']=='endpoint' and r['seed']=='1'}
        if len(q)==4:
            out+=['','| 差值与 95% 场景区间，百分点 | 无事故到达 | 事故 | 无事故超时 |','|---|---:|---:|---:|']
            for a,n in arms.items():out.append('| '+n+' | '+' | '.join(ci(q[a],k) for k in keys)+' |')
            out+=['','交互为新 D−新 B 减去旧 D−旧 B。一个训练种子的区间只反映场景波动。']
            if not (root/'SEED1.md').exists():save('SEED1.md',['# C_v13 首对完整评估','',*out,'','[逐车变化](vehicle_changes.csv) · [配对统计](paired.csv)'])
    return out
def publish():
    s=read(logs/'state.json')
    now=datetime.now().astimezone()
    time=now.isoformat(timespec='seconds')
    b=s['cv12'];gpu=s['gpu']
    active=read(logs/'active.json')
    current=active.get('task') if 'ended' not in active else None
    progress_rows={g:progress(root,g) for g in order}
    total=sum(x[0] for x in progress_rows.values())
    finished=[g for g,v in progress_rows.items() if v[2]]
    grad={}
    for r in table('gradient_metrics.csv'):grad[r['model']]=r
    curves=[r for r in table('learning_curve.csv') if allcars(r)]
    pairs=[r for r in table('paired.csv') if allcars(r) and r['available']=='True']
    latest={g:max([r for r in curves if r['model']==g and r['experiment']=='C_v13'],key=lambda r:int(r['step']),default={}) for g in order}
    firstpair=seed_one(curves,pairs)
    baseline=[r for r in table('common_states.csv') if r['experiment']=='C_v12' and r['step']=='100000' and r['actual']=='True' and r['scope']=='sample' and r['policy']=='deployment' and r['axis']=='accel']
    proxy='、'.join(r['model']+' '+number(r['sat_rate']) for r in baseline)
    oldstat=' → '.join(b['pending']) or '无'
    if b['pending']:
        former=b['pending'][0]
        oldstat+=f'，{former} 已记录 {progress(old,former)[0]:,}/300,000 步'
    nextup=next((g for g in order if g not in finished),None)
    stage=s['stage']
    if current in order and progress_rows[current][0]==0:stage=f'{current} 初始化、热身或起点评估，尚无正式更新记录'
    cpu=read(root/'reports/cpu_pass.json')
    short=read(root/'reports/short_test.json')
    lines=['# C_v13 晨报','',f'**{stage}**　{time}　正式更新 **{total:,} / 1,800,000**，完成 {len(finished)}/6 组。','',
        f"GPU 0 于 {s['time']} 记录 {gpu['used_MiB']:,} MiB，利用率 {gpu['util']}%，计算 PID {', '.join(gpu['pids']) or '无'}。"
        f"调度 PID {s['pid']}，队列子进程 {s['child'] or '无'}，执行 PID {active.get('pid') if current else '无'}。",
        f"C_v12 剩余 {oldstat}，调度锁{'持有' if b['locked'] else '释放'}，{'已正常结束' if b['reported'] else '尚无正常结束标识'}。最近记录为 {b['latest']}。",'',
        ' → '.join(order)+f"。下一未完成组为 {nextup or '无'}。CPU 短测{'通过' if cpu else '未完成'}，自动启动条件{'已配置' if s['cpu_ready'] else '准备中'}，GPU 短测{'通过' if short else '尚未通过或尚未执行'}。",
        estimate(s,progress_rows,now),'',
        f'**T1**　{first("T1.md")}','',f'**T2**　{first("T2.md")}','',f'**100K 共同状态**　旧版默认偏好的确定性纵向饱和率为 {proxy}。每组使用同一批 8,192 个旧 Replay 状态，属于冻结模型复核。','',*firstpair,'',
        '## 正式记录','',
        '| 组 | 实际更新 | 完整断点 | 固定评估 | 无事故到达 / 事故 / 无事故超时 | 2K 诊断节点 | 纵向饱和 | 向内转弱 | λ | 加权风险 / 跨步 |',
        '|---|---:|---:|---:|---|---:|---:|---:|---:|---:|']
    for g,(t,wall,done,speed) in progress_rows.items():
        row=latest[g]
        z=grad.get(g,{})
        boundary=read(root/g/'logs/last_boundary.json').get('step','—')
        counts=' / '.join(row['n_'+k] for k in keys) if row else 'NA'
        lines.append(f"| {g}{' ✓' if done else ''} | {t:,} | {boundary} | {row.get('step','—')} | {counts} | {z.get('step','—')} | "+
            ' | '.join([number(z.get('long_sat')),number(z.get('long_inward_lost')),number(z.get('lambda_eff'),'.4g'),
            ' / '.join(number(z.get(k),'.4g') for k in ['safety_applied','safety_temporal_applied'])])+' |')
    lines+=['','进度来自训练日志。权重精确到评估节点，5K 对应的完整状态在 5,008。上表为各组最新记录，不能跨节点直接比较。']
    if pairs:
        lines+=['','| 最新共同节点 | 种子 | 更新 | 无事故到达差 | 事故差 | 无事故超时差 |','|---|---:|---:|---:|---:|---:|']
        for r in pairs:
            if r['kind']=='latest' and r['seed']!='0':
                lines.append(f"| {arms[r['comparison']]} | {r['seed']} | {int(float(r['step']))} | "+' | '.join(number(r[k+'_delta'],'+.2f') for k in keys)+' |')
        lines+=['','差值单位为百分点。300K 前仅作进度观察。']
    lines+=['',*old_reference(curves),'[研究报告](REPORT_CV13.md) · [闭环驾驶](DRIVING.md) · [曲线](learning_curve.csv) · [配对](paired.csv) · [真实梯度](GRADIENTS.md) · [共同状态](COMMON.md) · [T1](T1.md) · [T2](T2.md)','',
          '[配置与恢复](RUN.md) · [状态](logs/state.json) · [后台日志](logs/watch.log) · [任务 PID](logs/jobs.jsonl) · [正式日志](logs/pipeline.log) · [分析日志](logs/analysis.log)']
    save('MORNING.md',lines)
    report=['# C_v13　压缩后熵与安全跨步反传','',f'{time}　已完成 {len(finished)}/6 组，正式更新 {total:,}/1,800,000。详见[晨报](MORNING.md)。','',
        '## 主要问题与证据','', *text('DRIVING.md').split('\n\n')[1:3], '',
        '每组独立初始化，沿用 10K 随机热身和读出初始化。未证明模拟器、采集器与全部训练状态可逐位共用，六组分别训练。相同种子且编码器、策略参数逐项相等时共享一次 0K 闭环评估，来源在 learning_curve.csv 的 shared_from。','',
        '单一训练改动是把原真实起点上的熵替换成两倍的变换后负对数密度样本估计。两维使用同一高斯噪声和稳定的 log Jacobian，均值直接导数为 −4 tanh(u)，logσ 直接导数为 2−4 tanh(u) σ ε。原熵系数、符号、起点权重和分母均保留，后续想象动作没有新增熵。改变同时涉及梯度方向、强度和探索，不能隔离为单一作用。','',
        'B 与 D 的收益和首次事故概率均用三步，显式风险项均保留。B 只截断风险经后继隐状态的反传。模型动作导数和一步 Adam 响应不能单独判断真实避险方向。仅在正式闭环对照中同时考察安全到达、事故与无事故超时。','',
        *firstpair,'',*old_reference(curves),'## 短测与运行成本','',f"CPU 短测{'已通过' if cpu else '待完成'}，用时 {cpu.get('elapsed',0):.1f} 秒。"+
        (f"GPU 短测 {short['disposable_updates']} 次独立更新，用时 {short['seconds']:.1f} 秒，恢复后参数最大误差 {short['resume_max_abs_weights']:.3g}。" if short else 'GPU 短测未完成。')+'短测计入正式更新数为零。','',
        '[实验配置](configs/experiment.json) · [启动和恢复](RUN.md) · [训练对应关系](alignment.csv)','']
    for f in ('DRIVING.md','GRADIENTS.md','COMMON.md','T1.md','T2.md'):
        if text(f):report.extend([text(f).replace('\n#','\n##').replace('# ','## ',1),''])
    save('REPORT_CV13.md',report)
def main():
    with (root/'reports/status.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (root/'gradients.py').is_file():
            dst=root/'gradient_metrics.csv'
            src=[root/g/'logs'/f for g in order for f in ['m1.jsonl','training.jsonl']]+[root/'gradients.py']
            if not dst.is_file() or any(p.exists() and p.stat().st_mtime_ns>dst.stat().st_mtime_ns for p in src[:-1]) or not (root/'GRADIENTS.md').exists():
                subprocess.run([sys.executable,'-B','gradients.py'],cwd=root,check=True)
        publish()
if __name__=='__main__':main()
