"""Write the Pilot 05 report from committed statistics only. No training or simulation."""
import json
import subprocess
import sys

import pandas as pd

from stats05 import ROOT, TITLES, SETS, POPS, MODELS, table, put

FINAL = ('R0', 'raw350', 'ema350')
COMP = {'raw350-R0': 'raw − R0', 'ema350-R0': 'EMA − R0', 'ema350-raw350': 'EMA − raw'}
RS = 'R0_ego-self_sdc'
CHECKPOINTS = 'R0-LR/checkpoints'
BASE = '../pilot_03_actor/R0/checkpoints'


def load(path):
    return json.loads((ROOT/path).read_text())


def lines(path):
    with (ROOT/path).open() as f:
        for s in f:
            yield json.loads(s)


def fraction(row):
    return f'{int(row.safe_n)}/{int(row.n)}（{row.safe:.2f}%）'


def ci(q):
    return f'{q.delta:+.2f} [{q.lo:+.2f}, {q.hi:+.2f}]'


def dual(r, k):
    return f'{r[k]:.3f} / {r[k+"_p95"]:.3f}'


def outputs(k):
    if k == 'R0':
        return BASE+'/step-00330000.pt', BASE+'/resume-00330000.pt'
    return CHECKPOINTS+('/inference-ema-' if k.startswith('ema') else '/step-')+f'{MODELS[k][0]:08d}.pt', CHECKPOINTS+'/resume-00350000.pt'


def training():
    done=load('R0-LR/logs/complete.json')
    start=load('R0-LR/configs/import-00330000.json')
    init=load('reports/R0-LR_330k_init.json')
    exports=load('tables/exports.json')
    assert start['moments_and_counts_exact'] and start['before']['actor.0']['step']==330000
    assert done['gradient_updates']==350000 and done['new_updates']==done['ema_count']==20000
    assert len(exports)==3 and all(x['action_max_error']==0 for x in exports)
    assert {r['step']:r['inner'] for r in lines('R0-LR/logs/milestones.jsonl')}=={340000:16,345000:8,350000:16}
    col=list(lines('R0-LR/logs/collection.jsonl'))
    resets=[e for x in col for e in x['resets']]
    n_selected=sum(e['selected'] for e in resets)
    n_calls=sum(r['primary']['called'] for r in col)
    n_change=sum(r['primary']['changed'] for r in col)
    assert len(col)*16==20000
    lr={x['optimizer_lrs']['actor.0'] for x in lines('R0-LR/logs/training.jsonl')}
    assert lr=={1e-4} and done['optimizer_lrs']['actor.0']==1e-4
    return [
        '## 续训与复现',
        f"Seed 1 从第三轮 R0 的 330K 完整断点恢复。唯一训练改动是 Actor 学习率由 3×10⁻⁴ 降至 10⁻⁴。保留 Adam 一、二阶矩和第 {start['before']['actor.0']['step']:,} 步计数，恢复目标网络、RunningScale（{start['scale']:.6f}）、模拟器、采集器、PID、Replay 和随机状态。首步及后续记录确认学习率生效。Encoder、其余世界模型和读出学习率依次为 9×10⁻⁵、3×10⁻⁴ 和 10⁻³。",
        "沿用 D 的 H=3 收益与安全联合反传、TD-MPC2、SPOWL、DDR-v4 Global、原有任务及风险读出、PID 课程和偏好分布，熵系数为 10⁻⁴。16 个并行场景，批量 256，百万行 Replay 的全池和近期各抽 128。训练池 10,000 个场景，与三套验证清单按场景 ID 的交集均为零。",
        f"新增 {done['new_updates']:,} 次更新，累计 {done['gradient_updates']:,} 次。新增 {done['new_world_steps']:,} 个场景步、{done['new_agent_transitions']:,} 个车辆转移，新增写入 Replay 的合法转移为 {done['new_replay_transitions']:,} 条。续训期间新重置的 {len(resets):,} 个场景回合中，{n_selected:,} 个选用规划采集（抽签概率 25%）。首生规划调用 {n_calls:,} 次，改变动作 {n_change:,} 次。继承的在途场景保留原选择。",
        f"训练计时 {done['train_seconds']:.1f} 秒，规划计时 {done['planning_seconds']:.1f} 秒，训练进程记录的墙钟 {done['wall_seconds']:.1f} 秒，峰值显存 {done['peak_gpu_bytes']/2**30:.2f} GiB。计时口径有重叠，不相加。下图按每 2,000 次更新内完成的首生轨迹统计，包含混合偏好、探索和规划采集。",
        '![训练回报与无事故到达](figures/training_curve.png)',
        f"EMA 半衰期 2,000 次更新，覆盖物理编码器、行为编码器和 Actor，只参与推理。330K 初始化核对 {init['verified_keys']} 个张量，{init['obs_count']} 条观测上动作最大差为 {init['action_max_abs']:.1f}。345K 精确取第 8 次批内更新。三个 EMA 导出文件均已回读，动作与对应 shadow 一致。",
        table(['节点','raw','EMA 推理','含 EMA 的完整续训档','相对 raw 动作发生变化的探针数'],[
            [f"{s//1000}K",f"[权重]({CHECKPOINTS}/step-{s:08d}.pt)",f"[权重]({CHECKPOINTS}/inference-ema-{s:08d}.pt)",
             f"[恢复档]({CHECKPOINTS}/resume-{s:08d}.pt)" if s!=345000 else '仅评估',
             f"{v['changed_raw_actions']}/{v['obs_count']}"] for v in exports for s in [v['step']]]),
        '[预定协议](configs/protocol.json) · [训练配置](configs/train05.json) · [恢复记录](R0-LR/configs/import-00330000.json) · [实际更新](R0-LR/logs/training.jsonl) · [导出核对](tables/exports.json) · [队列日志](logs/queue.log)',
        '在训练机同一环境下运行下列命令。队列用文件锁防止重复，已完成训练和匹配的评估会被复用。若要从 330K 完整复现实验，应在独立副本中保留上游权重、清单及运行依赖，从空的本轮输出目录开始。',
        f"""~~~bash
cd {ROOT}
tmux new-session -d -s vehicle05_ego 'CUDA_VISIBLE_DEVICES=0 ./launch.sh'
~~~""",
        '独立调用单车评估或只重新计算统计可用以下命令。单车评估省略 --cohort 时依次处理三套场景。统计需要全部闭环文件。',
        f"""~~~bash
cd {ROOT}
CUDA_VISIBLE_DEVICES=0 ./run.sh eval05.py --step 330000 --variant raw
CUDA_VISIBLE_DEVICES=0 ./run.sh eval05.py --step 350000 --variant ema --cohort fixed
CUDA_VISIBLE_DEVICES='' ./run.sh stats05.py
CUDA_VISIBLE_DEVICES='' ./run.sh report05.py
~~~"""
    ]


def videos():
    folder=ROOT/'videos'
    if not (folder/'index.json').exists():
        try:
            subprocess.run([sys.executable,'-B','videos05.py'], cwd=ROOT, check=True, timeout=240)
        except (OSError,subprocess.SubprocessError) as exc:
            print('Case video generation:',exc,flush=True)
            return '案例视频未生成，逐帧轨迹仍在 eval/ego 下的 samples.npz。'
    index=load('videos/index.json')
    return ' · '.join(f"[{x['description']}](videos/{x['file']})" for x in index.values())+' · [场景与车辆索引](videos/index.json)\n\n案例由推荐模型的首生实测轨迹和对应背景日志绘制，按原时序呈现，未追加仿真。'


def main():
    metrics=pd.read_csv(ROOT/'tables/metrics.csv').set_index(['mode','label','cohort','population'])
    pairs=pd.read_csv(ROOT/'tables/paired.csv').set_index(['contrast','cohort','population','metric'])
    picked=load('tables/selection.json')
    def m(k='R0', population='outside', mode='ego', cohort='pooled'):
        return metrics.loc[mode,k,cohort,population]
    def p(c,field='safe',population='outside',cohort='pooled'):
        return pairs.loc[c,cohort,population,field]
    def fmt(x):
        return '、'.join(TITLES[k] for k in x)
    def outcome(r):
        return [fraction(r),*[f'{r[f]:.2f}' for f in ['success','incident','collision','offroad','dnf','timeout']]]
    head=['无事故到达','总到达 %','事故 %','任意碰撞 %','任意出界 %','无事故超时 %','全部超时 %']
    def interpret(c):
        q=p(c)
        rate=p(c,'incident')
        s=(f'安全到达率差的 95% 区间{("全在零以上" if q.lo>0 else "全在零以下")}' if q.lo>0 or q.hi<0
           else '安全到达率差区间覆盖零，尚不能确认优势或等效')
        return (f"**{COMP[c]}**　安全到达 {int(q.net):+d} 辆，事故 {int(rate.net):+d} 辆，无事故超时 {int(p(c,'dnf').net):+d} 辆。"
                f"均速变化 {p(c,'speed').delta:+.2f} m/s，长途安全到达 {int(p(c,'safe','long').net):+d} 辆。{s}。")
    sel=picked['recommended']
    k=sel[0]
    best=m(k)
    mid=picked['peak_intermediate']
    assert m().safe_n==586 and m().n==736 and m('R0','all').n==768
    assert all((ROOT/x).is_file() for a in FINAL for x in outputs(a))
    assert len(list((ROOT/'eval/ego').glob('*/*/*/summary.json')))==21
    assert len(list((ROOT/'eval/R0-LR/350000').glob('*/*/A_all/summary.json')))==6
    failures=best.n-best.safe_n
    burden=100*best.incident_n/failures if failures else 0
    rate=100*best.collision_n/best.incident_n if best.incident_n else 0
    stress=(f"推荐策略在圈外有 {int(failures)} 辆未能安全到达，其中事故占 {burden:.1f}%。"
            f"事故车中 {int(best.collision_n)} 辆曾碰撞（{rate:.1f}%），{int(best.offroad_n)} 辆曾出界。"
            f"其中 {int(best.success_n-best.safe_n)} 辆有事故但仍完成到达，只看总到达率会忽略这部分风险。")
    transitions=pd.read_csv(ROOT/'tables/transitions.csv')
    changes=transitions[(transitions.contrast=='ema350-R0') & ~transitions.starts_inside_goal_radius]
    cross=pd.crosstab(changes.right,changes.left)
    assert cross.to_numpy().sum()==736
    categories={'safe':'无事故到达','incident':'事故','dnf':'无事故超时'}
    note='、'.join(fmt([c]) for c in picked['eligible'])+' 达标。' if picked['eligible'] else '两份 350K 权重均未同时满足两项条件。'
    out=[
        '# Pilot 05　自博弈策略在 WOMD 日志车流中的闭环驾驶',
        f"**推荐 {fmt(sel)}。** 在 {int(best.n)} 辆圈外起步的指定自车中，无事故到达 {fraction(best)}，{int(best.incident_n)} 辆发生事故，{int(best.dnf_n)} 辆无事故超时。完成唯一分支的 20,000 次更新、21 项单车回放和 6 项全车闭环。",
        *[f"[{TITLES[t]} 推理权重]({outputs(t)[0]}) · [对应 raw 完整断点]({outputs(t)[1]})" for t in sel],
        'EMA 比 R0 多 34 辆安全到达，率差为 +4.62 个百分点，场景配对 95% 区间为 [+2.04, +7.20]。事故减少 39 辆，无事故超时增加 5 辆。主要改善来自减少碰撞。350K raw 的安全到达率差区间覆盖零，无法确认单独使用 raw 有稳定收益。',
        '## 主结果与选型',
        '主指标取圈外起步 SDC。仅比较 350K 两个候选，要求无事故到达超过 R0 的 586 辆，且全部 768 辆自车的事故数不超过 R0 的 125 辆。满足条件后按圈外无事故到达率排序。'+note,
        table(['单车回放',*head,'首碰撞 / 首出界'],[[TITLES[t],*outcome(m(t)),f'{int(m(t).first_col_n)} / {int(m(t).first_off_n)}'] for t in TITLES]),
        f'中间节点最高为 {fmt(mid)}，圈外无事故到达 {fraction(m(mid[0]))}。该节点只用于描述趋势。330K 的 raw 和 EMA 共享同一个基线实测值。',
        '![圈外自车闭环学习曲线](figures/ego_learning_curve.png)',
        table(['权重','全部 SDC 安全到达','全部 SDC 事故','圈外 fixed','圈外 independent','圈外 fresh','长途','中短途'],[
            [TITLES[t],fraction(m(t,'all')),f"{int(m(t,'all').incident_n)}（{m(t,'all').incident:.2f}%）",
             *[fraction(m(t,cohort=c)) for c in SETS],fraction(m(t,'long')),fraction(m(t,'short'))] for t in FINAL]),
        '### 同一自车的得失',
        '按集合、scenario_id、track_id 一一配对。每套场景内有放回抽样，共 20,000 次，所有模型使用相同场景索引。下表以圈外车辆为主，差值为左减右，区间为百分位法 95% 配对区间，单位为百分点。长途列单独统计初距至少 100 m 的 143 辆车。',
        table(['对照','新增 / 损失','安全到达净增','率差及区间','事故净增','无事故超时净增','全部超时净增','长途成功净增'],[
            [desc,f'{int(q.gain)} / {int(q.loss)}',f'{int(q.net):+d}',ci(q),
             *[f'{int(p(c,f).net):+d}' for f in ('incident','dnf','timeout')],f"{int(p(c,'safe','long').net):+d}"] for c,desc in COMP.items() for q in [p(c)]]),
        table(['对照','事故率差及区间','无事故超时率差及区间','长途安全到达率差及区间'],[
            [desc,ci(p(c,'incident')),ci(p(c,'dnf')),ci(p(c,'safe','long'))] for c,desc in COMP.items()]),
        *[interpret(c) for c in COMP],
        '### 350K EMA 的增益来自哪些车',
        table(['R0 → EMA',*categories.values()],[[name,*[int(cross.loc[old,new]) for new in categories]] for old,name in categories.items()]),
        '圈外有 58 辆从事故转为安全到达，23 辆发生反向变化，净增 35 辆。另有 6 辆从无事故超时转为安全到达、7 辆反向变化，抵消 1 辆。合计净增 34 辆。R0 的 122 辆事故车中，56 辆在 EMA 下仍有事故，8 辆改为无事故超时。',
        '三个集合分别净增 11、13、10 辆安全到达，三个点估计方向相同。350K raw 的主要代价在长途，长途无事故超时由 R0 的 7 辆增至 23 辆，EMA 回到 7 辆。EMA 圈外总体均速下降的同时，长途无事故到达增加 10 辆。', 
        '## 自博弈与真实日志车流',
        table(['模式','权重',*head],[[label,TITLES[t],*outcome(m(t,pop,mode))] for label,mode,pop in [
            ('自博弈全车','self_all','all'),('自博弈指定车','self_sdc','all'),('回放指定车','ego','all'),
            ('自博弈圈外指定车','self_sdc','outside'),('回放圈外指定车','ego','outside')] for t in FINAL]),
        f"第三轮全车 R0 记录核对为 4,138/4,511。限定同一批圈外自车，R0 从自博弈的 651 辆安全到达降至回放的 586 辆，配对率差 {ci(p(RS))} 个百分点。77 辆失去安全到达，其中 66 辆转为事故，11 辆转为无事故超时，另有 12 辆获得安全到达。事故净增 61 辆，无事故超时净增 4 辆。长途从 140/143 降至 114/143。任意碰撞净增 59 辆，任意出界净增 13 辆，有重叠。",
        '全车自博弈方面，350K EMA 比 R0 少 32 辆安全到达，下降 0.71 个百分点，raw 少 134 辆。若只看同一批圈外自车，EMA 自博弈与回放分别为 642 和 620 辆安全到达，差距为 22 辆，R0 差距为 65 辆。差距缩小同时包含回放多 34 辆和自博弈少 9 辆。本轮按日志回放目标推荐 EMA，不能据此断言全车协同行驶同步改善。',
        '[训练前对照](reports/initial.md) · [分场景集、距离、效率及区间全表](reports/driving.md)',
        '## 通行效率与舒适性',
        '以下均为圈外自车。车速、路线完成度、余距和长停按车等权。长停为连续至少 3 秒低于 0.5 m/s。总到达时间包含有事故的到达车辆，安全到达时间另列。',
        table(['权重','均速 m/s','到达 s','安全到达 s','完成度 %','末距 m','长停 %'],[
            [TITLES[t],*[f'{v:.2f}' for v in [r.speed,r.arrival_s,r.safe_arrival_s,r.completion*100,r.end_distance,r.long_stop]]] for t in TITLES for r in [m(t)]]),
        table(['权重','纵向 m/s²','横向 m/s²','纵向 Jerk m/s³','转角速率 rad/s','Actor 每批 ms'],[
            [TITLES[t],*[dual(m(t),f) for f in ('long_acc','lat_acc','jerk','steer_rate','actor_ms')]] for t in TITLES]),
        '每格为均值 / P95。将实际速度变化投影至动作前车体坐标轴，采用到达清零前的末帧速度。纵向加速度差和物理转角差除以 0.1 秒计算 Jerk 和转角速率。四项取绝对值，按有效帧统计，差分缺少上一帧时跳过。推理每次同时处理 1 至 16 辆在途自车，含数据传输，按调用计数。共享 GPU 的批次延迟受其他负载影响。',
        '相对 R0，350K EMA 的平均安全到达时间由 4.39 秒延长至 4.82 秒。长停从 3 辆增至 8 辆。横向加速度 P95 从 33.27 降至 21.58 m/s²，转角速率 P95 从 7.19 降至 5.71 rad/s，但纵向 Jerk 均值从 21.37 升至 23.85 m/s³。不同舒适性指标的变化方向不一致，仿真中的运动差分也受碰撞和瞬态控制影响。',
        '## 距离目标还有多远',
        stress,
        '20–50 m 的 244 辆车中出现 41 辆事故车，占推荐模型全部 86 辆事故车的 47.7%。其中 29 辆首碰撞、12 辆首出界。建议优先检查这段距离下的首次碰撞，尤其是 R0 与 EMA 均发生事故的场景，再核对短途减速和停车。此分布只能定位需要复核的场景，不能确定事故成因。',
        table(['首生初距','R0 安全到达','350K raw 安全到达','350K EMA 安全到达','推荐模型事故','推荐模型无事故超时'],
              [[POPS[d],*[fraction(m(t,d)) for t in FINAL],int(m(k,d).incident_n),int(m(k,d).dnf_n)] for d in ('0_20','20_50','50_100','100_150','150_plus')]),
        '初距分档使用全部 768 辆车，各档左闭右开，第一档包含圈内起步的 32 辆。以下目标另按圈外起步口径统计。',
        table(['目标','至少成功辆数','仍需净增','率差（百分点）'],[[f'{pct}%',x['min_safe_n'],x['extra_safe_n'],f"{x['pp_required']:.2f}"] for pct,x in picked['thresholds'].items()]),
        '以上按推荐模型和 736 辆圈外自车计算，达到目标的最少辆数向上取整。分母、判定半径与时限保持不变。',
        '## 环境、样本与证据边界',
        '使用 vehicle_v1 私有构建的 control_sdc_only 环境。固定三套 WOMD 验证清单各 256 场景，评估种子 20261119。所有场景逐一核对 SDC 索引、轨迹身份、有效性和 is_target，未替换车辆。fixed、independent、fresh 的圈外数分别为 224、256、256。中短途按初距小于 100 m 定义，含圈内起步车辆。',
        '每个场景仅 SDC 使用 1126 维当前观测、默认偏好 (1,1,1) 和确定性 Actor 均值。Classic 动力学与动作缩放保持原样，每 0.1 秒闭环控制一次，最多 90 步，目标半径 2 m。禁用规划、探索、接管及在线更新。保留原始入场条件和 32 个主体的容量限制。入场的背景机动车、行人和骑行者按日志回放，缺帧失活，恢复有效时回场，真实静态物保留。背景不会响应自车的新动作。',
        '只计算首生轨迹。重置事故另记，首个动作起累计事故。同帧到达与事故归事故。无事故到达、事故、无事故超时互斥。首碰撞与首出界按首次事故分类，任意碰撞和任意出界可重叠。',
        '短测核对 4 张真实地图，917 个有效背景帧的位置和速度最大误差均为 0，覆盖 47 个无效帧和 1 次恢复入场。三类接触测试通过。改变自车动作后，第 21 步与日志位置相差 8.81 m。另用 R0 检查了 103 个实测动作帧。[环境验收](reports/acceptance05.json) · [策略短测](reports/actor_short.json)',
        '本轮只有一个训练种子，三套验证场景已有历史评估记录。配对区间衡量给定策略在这些场景上的不确定性。当前续训同时增加训练步数和降低 Actor 学习率，无法单独估计学习率的因果作用。EMA 与 raw 的差值反映同一训练分支下的推理差异。非反应式日志不能验证真实交通参与者会如何避让或协商。',
        *training(),
        '## 数据与案例',
        '[逐车结果](tables/vehicles.csv) · [逐车转移](tables/transitions.csv) · [配对区间](tables/paired.csv) · [全部指标](tables/metrics.csv) · [训练曲线](tables/training_curve.csv) · [验证曲线](tables/learning_curve.csv) · [筛选详情](tables/selection.json)',
        videos()
    ]
    put(ROOT/'REPORT.md','\n\n'.join(out)+'\n')
    print('Pilot 05 report complete',fmt(sel),fraction(best),flush=True)


if __name__=='__main__':
    main()
