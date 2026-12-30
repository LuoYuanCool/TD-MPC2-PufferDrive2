"""CPU report, reads only committed audit/assessment artifacts."""
from score33 import *
import time
def fetch(name):return pd.read_csv(T/(name+'.csv'))
def read(path):return json.loads((J/path).read_text())
def plot(pairs,a):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    fig,(x,y,z)=plt.subplots(3,1,figsize=(11,8),sharex=True,gridspec_kw={'height_ratios':[1.8,1,1]})
    ks=a.k/1000
    x.plot(ks,a.rate,lw=1.8,c='#075d84',marker='.' if len(a)<20 else '',label='Pilot33 raw')
    for n,col,marker in [(29,'#ac6127','o'),(31,'#12864d','s'),(32,'#7c7491','^')]:
        b=pairs[(pairs.ref==n)&pairs.available]
        if not len(b):continue
        x.scatter(b.k/1000,b.ref_success/48.61,s=15,c=col,marker=marker,label='Pilot31-D' if n==31 else 'Pilot'+str(n))
    x.axhline(95,ls='--',lw=1,c='#87322b',label='95%')
    x.set_ylabel('Safe arrival (%)');x.set_ylim(0,102)
    x.legend(ncol=5,frameon=False,loc='lower right',fontsize=9)
    y.plot(ks,a.collision/48.61,color='#b04c48',label='Collision')
    y.plot(ks,a.offroad/48.61,color='#d28731',label='Off road')
    y.plot(ks,a.timeout/48.61,color='#595376',label='Timeout')
    y.set_ylabel('First outcome (%)');y.legend(frameon=False,ncol=3)
    if (T/'flow.csv').exists():
        f=fetch('flow');v=f.loc[f.gap==1000]
        z.fill_between(v.k.to_numpy()/1000,0,v.new.to_numpy(),alpha=.65,color='#007c84',label='Gained')
        z.fill_between(v.k.to_numpy()/1000,0,-v.lost.to_numpy(),alpha=.65,color='#c55936',label='Lost')
        z.plot(v.k/1000,v.net,lw=1.15,c='#1e3542',label='Net')
        z.legend(frameon=False,ncol=3)
    z.set_xlabel('Committed updates (thousands)');z.set_ylabel('Cars per 1k')
    for ax in (x,y,z):
        ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.2)
        for t in (226.224,330):
            if t<=ks.max():ax.axvline(t,color='#484b52',lw=.9,ls=':')
    x.set_title('Pilot33   /   768 fixed maps, 4,861 cars, single deterministic policy',loc='left',weight='bold',fontsize=14,pad=13)
    fig.tight_layout()
    fig.savefig(D/'curve.png',dpi=144);plt.close(fig)
def overlap(k):
    dev={int(row['map_id']) for row in table(Path('official/dev.csv'))}
    confirm=set(json.loads(Path('split.json').read_text())['confirm'])
    warm=set();native=set()
    for name,target in [('preheat',warm),('episodes',native)]:
        for s in (J/f'logs/{name}.jsonl').open():
            if not s.endswith('\n'):break
            g=json.loads(s)
            if g['world_steps']>10000+((k+15)//16)*16:continue
            target.add(g['map_id'])
    union=warm|native
    return dict(dev=len(dev),confirm=len(confirm),preheat=len(warm),native=len(native),both=len(union),
        dev_seen=len(dev&union),confirm_seen=len(confirm&union))
def report():
    q=read('diagnosis/audit.json')
    check=read('ck/latest.json');stats=fetch('mechanisms');a=fetch('performance');p=fetch('paired')
    plot(p,a)
    x=overlap(q['k'])
    (D/'exposure.json').write_text(json.dumps(x))
    last=a.iloc[-1];best=a.loc[a.success.idxmax()];stop=int(last.k)
    complete=(q['k']==stop==350000 and len(a)==350 and (D/'follow350.json').exists() and (J/'proof/verified_end.json').exists() and (D/'confirm.json').exists())
    lines=[];emit=lines.append
    emit('# Pilot33 单 Actor 全车自博弈'+('实验结果' if complete else '阶段记录'))
    emit(f"\n运行编号 `{q['run']}`，seed=1。更新时间为 {time.strftime('%Y-%m-%d %T')}，北京时间。")
    emit(f"\n正式联合提交核验至 {q['k']:,} 步，共 {q['packets']} 包。计划与实际进入辅助路径各 {q['aux']:,} 次，末次为第 {q['last']:,} 步。全车评测完成 {len(a)} 个时点。")
    emit(f"\n最新评测为 {stop:,} 步，安全到达 **{last.success}/4,861（{last.rate:.2f}%）**，碰撞 {last.collision}，驶出 {last.offroad}，超时 {last.timeout}。与 4,618 辆门槛的有符号差为 {last.success-4618:+d} 辆。")
    emit(f"\n当前观测到的最高成绩为 {int(best.k):,} 步 {int(best.success)}/4,861，和末点相差 {best.success-last.success} 辆。")
    grid=set(a.loc[(a.k%10000==0)&(a.success>=4618)].k)
    trips=sorted(i for i in grid if i+10000 in grid and i+20000 in grid)
    emit('\n按预定整万步网格，'+(f'首次连续三次达到门槛的起点为 {trips[0]:,} 步。' if trips else '尚未连续三次达到 95%。'))
    if complete:
        window=a[a.k>=330000]
        t=read('diagnosis/confirm.json');sel=read('diagnosis/selected.json')
        assert t['actor']==sel['actor']==best.actor and t['k']==best.k
        emit(f"\n330k–350k 的 21 个逐千步观测点平均 {window.rate.mean():.2f}%，最低 {window.rate.min():.2f}%，最高 {window.rate.max():.2f}%。")
        emit(f"\n按开发集最高分、平手取较早步锁定唯一的 {t['k']} 步 raw 模型。512 图确认集一次评测成功 {t['success']}/{t['n']}（{t['rate']:.2f}%），碰撞 {t['collision']}、驶出 {t['offroad']}、超时 {t['timeout']}。")
    emit('\n![全车成功率、首次结局及相邻千步救回与丢失](curve.png)')
    emit('\n## 同期逐车对照')
    emit('\n正差表示 Pilot33 增加。按 768 张地图整体重采 3,000 次，给出安全到达率差的点态 95% 区间，单位为百分点。只配对地图、场景、车辆和主车标记完全相同的记录。无可比记录的点见 paired.csv。')
    emit('\n| 步数 | 对照 | 对照成功 | 本轮成功 | 新增 | 丢失 | 净增 | 事故净增 | 95% 区间 |\n|---:|---|---:|---:|---:|---:|---:|---:|---|')
    for arm in (29,31,32):
        d=p[(p.ref==arm)&p.available]
        rows=d[d.k.isin({1000,5000,10000,25000,50000,60000,64000,100000,130000,155000,200000,250000,300000,330000,350000,best.k,d.k.max()})]
        for r in rows.itertuples():
            emit(f"| {r.k} | {arm}{'-D' if arm==31 else ''} | {r.ref_success:.0f} | {r.success:.0f} | {r.new:.0f} | {r.lost:.0f} | {r.net:+.0f} | {r.incident_net:+.0f} | [{r.lo_pp:.2f}, {r.hi_pp:.2f}] |")
    emit('\n## 已学能力与新解转化')
    if (T/'retention.csv').exists():
        emit('\n固定三组对照在 50k 和 51k 都已成功的 2,339 辆车。初始覆盖要求两次成功，九次保持只考察 52k 至 60k，全程保持同时要求初始两次成功。四方交集和各自已会集合见 retention.csv。')
        for r in fetch('retention').query('scope=="fixed"').itertuples():
            emit(f"\n- Pilot{r.ref} 初始 {r.initial} 辆，后九次全过 {r.all9} 辆（{r.absolute9_pct:.2f}%），十一点全过 {r.all11} 辆（{r.absolute11_pct:.2f}%）。")
    emit(f"\n新解预注册 {q['enroll']} 图，已复测 {q['follow']} 图次，尚未到期或未落盘 {q['pending']} 图次。分母随复测间隔变化。")
    if (T/'transfer.csv').is_file():
        for r in fetch('transfer').itertuples():
            emit(f"\n- +{r.gap//1000}k 的自主复测中，目标车通过 {r.successful}/{r.targets}，原成功保持 {r.prior_ok}/{r.prior}，同时救回全部目标、保留原成功且无新增事故的场景为 {r.clean}/{r.m}。相对原始自主基准新增事故 {r.extra_incidents} 辆。")
    if (T/'flow.csv').exists():
        f=fetch('flow')
        for g in [1000,10000]:
            v=f[f.gap==g]
            if len(v):emit(f"\n间隔 {g//1000}k 的 {len(v)} 次比较中，平均新增 {v.new.mean():.1f} 辆，平均丢失 {v.lost.mean():.1f} 辆，平均净增 {v.net.mean():.1f} 辆。已有失手记录后再次失手共 {v.again.sum()} 车次。")
    emit('\n## 各项监督的真实作用')
    emit('\n主干从随机初始化开始，先以随机动作完成 10,000 个环境步。零步主优化器状态都为空。每个正式步以 256 个样本执行三步随机想象主更新，每第 1、9、17 等步加入辅助梯度。每包选首个辅助事件做同矩 Adam 对照。表中参数改变只计超过同一算法数值残差的实测对照，不外推到其他步。动力学项比较的是预测状态对应的控制输出。')
    emit('\n| 机制 | 非空 | 非零 | 合入 | 平均相对范数 | 参数改变/对照 | 输出改变 |\n|---|---:|---:|---:|---:|---:|---:|')
    for r in stats.itertuples():
        emit(f"| {r.mechanism} | {r.nonempty} | {r.raw} | {r.written} | {r.mean_ratio:.3g} | {r.changed}/{r.probes} | {r.action} |")
    emit('\n首包只有一个合格新解。首次合格训练反馈发生在第 2,001 步的样本中，正常释放成功、联合撤除后碰撞。编码器与 Actor 首次出现该项非零合入均为 2,049 步。原进程响应比例的日志字段与梯度范数比重名，保留其梯度比口径。独立复算单列零损失静默，未用该日志值推断响应偏差或改动优化规则。')
    if (T/'holdout_summary.csv').exists():
        for r in fetch('holdout_summary').query('window=="all"').itertuples():
            emit(f"\n预留分支 h={r.h}，有效 {r.n} 对。纵向与转向响应平均绝对误差 {r.accel:.4f}、{r.turn:.4f}，纵向绝对水平误差 {r.absolute_long:.4f}，安全到达翻转对 {r.flips}，预测打平 {r.ties}，方向命中 {r.hit}/{r.flips-r.ties}。")
    emit('\n## 实验边界')
    emit(f"\n辅助池为 5,428 图。原生采集沿用既有 10,000 图入口，包含全部开发与确认图。已结束的预采和原生轨迹中可核实访问过 {x['dev_seen']}/{x['dev']} 张开发图、{x['confirm_seen']}/{x['confirm']} 张确认图。此处只统计已结束且归档的轨迹。")
    emit('\n评测固定 FP32 和种子 20261119。所有初始活动车使用同一 raw 策略，确定性执行 tanh 均值，逐车第一终局，同帧事故优先，其余车辆仍实时响应。单种子和地图级区间不能证明跨训练随机种子的稳定性。对照存在多处算法差异，单分支梯度、参数位移与探索转化均不能独立证明最终因果增益。')
    name='REPORT.md' if complete else 'PROGRESS.md'
    (D/(name+'.tmp')).write_text('\n'.join(lines)+'\n');(D/(name+'.tmp')).replace(D/name)
    print(name,q['k'],stop)
if __name__=='__main__':report()
