"""Generate the pilot 04 decision page from real completed cells only."""
import csv
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
GROUPS=('M25','A0')
CANDS=('M25_raw','A0_raw','M25_ema','A0_ema')
SETS=('fixed','independent','fresh')
EFFECTS=(('M25_raw','A0_raw'),('M25_ema','M25_raw'),('A0_ema','A0_raw'))
def read(path):
    return json.loads((ROOT/path).read_text())

def rows(name,*keys):
    with (ROOT/'tables'/f'{name}.csv').open(newline='') as src:
        data=list(csv.DictReader(src))
    result={tuple(d[k] for k in keys):d for d in data}
    assert len(result)==len(data)
    return result

def title(k):
    return k.replace('_ema','-EMA').replace('_raw','-raw')

def table(columns, data):
    return '\n'.join('|'+'|'.join(map(str,r))+'|' for r in
        [columns,['---']+['---:']*(len(columns)-1),*data])

def main():
    cfg = read('configs/experiment.json')
    choice = read('tables/selection.json')
    deploy = read('tables/deployment.json')
    tr = read('tables/training.json')
    main_model = choice['recommended']
    assert main_model==deploy['recommended'] and all(Path(deploy[k]).exists() for k in ('policy','raw_resume'))
    assert sum(tr[g]['current']['counts']['new_updates'] for g in GROUPS)==cfg['total_formal_updates']==60000
    checks=[]
    for g in GROUPS:
        origin=cfg['groups'][g]['start_updates']
        done=read(f'{g}/logs/complete.json')
        assert done['new_updates']==350000-origin and done['vector_steps']==22500
        assert done['ema_count']==20000 and done['total_world_steps']==360000
        with (ROOT/g/'logs/milestones.jsonl').open() as file:
            marks=[json.loads(r) for r in file if r.strip()]
        assert [m['step'] for m in marks]==cfg['groups'][g]['evaluation_steps']
        for m in marks:
            assert m['step']==m['actor']==m['readout']==m['ema_count']+330000
            assert m['inner']==(8 if m['step']==345000 else 16)
        for k in cfg['groups'][g]['milestones']:
            assert (ROOT/g/'checkpoints'/f'resume-{k:08d}.pt').is_file()
        init, later = [read(f'reports/{g}_{k}.json') for k in ('330k_init','340k_ema')]
        imp=read(f'{g}/configs/import-{origin:08d}.json')
        count=sum(len(v['parameters']) for v in imp['ema_modules'].values())
        assert imp['moments_and_counts_exact'] and imp['assignment_restored']
        assert all(v['passed'] and v['all_keys_exact'] and v['verified_keys']==count for v in (init,later))
        assert init['obs_hash']==later['obs_hash'] and init['action_max_abs']==0
        assert deploy['checkpoints'][g]['action_max_error']==0 and later['ema_count']==10000
        checks.append([g,count,init['obs_count'],init['action_max_abs'],f"{later['encoder_l2']:.6f}",
                       f"{later['actor_l2']:.6f}",f"{later['action_l2_mean']:.6f}",
                       f"{later['action_l2_p95']:.6f}",f"{later['actions_changed']}/{later['obs_count']}"])
    metrics=rows('metrics','cohort','population','label')
    paired=rows('paired','cohort','population','label','metric')
    flow=rows('transitions','cohort','population','label')
    swings=rows('stability','cohort','population','label')
    def value(k,f='safe_n',p='all',c='pooled'):
        return float(metrics[c,p,k][f])
    def safe(k,p='all'):
        return f"{value(k,p=p):,.0f}/{value(k,'n',p):,.0f}"
    def score(k):
        return [title(k),f"{safe(k)}（{value(k,'safe'):.2f}%）",
                *[int(value(k,x+'_n')) for x in ('incident','dnf','first_col','first_off','collision','offroad')],
                f"{value(k,'speed'):.2f}",safe(k,'long'),safe(k,'short')]
    def effect(a,b,c='pooled',suffix=''):
        label=a+suffix+'-'+(b if b=='R0' else b+suffix)
        return paired[c,'all',label,'safe']
    def interval(a,b,c):
        d=effect(a,b,c)
        return f"{float(d['difference']):+.2f} [{float(d['low']):+.2f}, {float(d['high']):+.2f}]"
    def comparison(a,b):
        key=a+'-'+b
        v=effect(a,b)
        avg=effect(a,b,suffix='_avg')
        move=flow['pooled','all',key]
        flags=choice['flags'][key]
        notes=[]
        if flags['opposite']:
            notes.append('合计终点与三点均值反向')
        if flags['only_one_improved']:
            notes.append('仅 '+flags['improved_sets'][0]+' 改善')
        return [title(a)+' − '+title(b),f"{float(v['net']):+.0f}",f"{float(v['difference']):+.2f}",
                f"{float(avg['difference']):+.2f}",f"{float(move['rescued']):.0f} / {float(move['lost']):.0f}",
                *[f"{value(a,k)-value(b,k):+.0f}" for k in ('incident_n','first_off_n','dnf_n')],
                *[f"{value(a,p=k)-value(b,p=k):+.0f}" for k in ('long','short')],'，'.join(notes) or '—']
    def interpret(a,b):
        d=effect(a,b)
        flags=choice['flags'][a+'-'+b]
        count=len(flags['improved_sets'])
        net=float(d['net'])
        return (f"{title(a)} 相对 {title(b)} 无事故到达 {net:+.0f} 辆（{float(d['difference']):+.2f} 个百分点），"
                f"{count} 套场景增加，三节点平均差 {float(effect(a,b,suffix='_avg')['difference']):+.2f} 个百分点。"
                + ('终点与三节点均值方向相反。' if flags['opposite'] else ''))
    def costs(k):
        return (f" {title(k)}，无事故到达 {safe(k)}（{value(k,'safe'):.2f}%），相对 R0 事故 {value(k,'incident_n')-268:+.0f} 辆、"
                f"首出界 {value(k,'first_off_n')-91:+.0f} 辆、长途成功 {value(k,p='long')-834:+.0f} 辆，"
                f"与 92% 目标的差为 {value(k)-4151:+.0f} 辆。")
    text=['# 第四轮全车纯 Actor 评估 · Seed 1',
          f"**推荐 {title(main_model)} {choice['step']//1000}K**。完成 60,000 次新增更新和 39 项新闭环，另复用 9 项历史结果。",
          f"推理权重 `{deploy['policy']}`\n\n对应 raw 完整恢复档 `{deploy['raw_resume']}`",
          table(['策略','无事故到达','事故','无事故超时','首碰撞','首出界','任意碰撞','任意出界','均速 m/s','长途成功','中短途成功'],
                [score(k) for k in ('R0',*CANDS)]),
          '1. **采集方式**　'+interpret(*EFFECTS[0])+'三套的场景配对区间均覆盖零，尚不能确认优势。'+f"仅考虑 raw 时，按替换门槛选 {title(choice['raw_recommended'])}。"
          +'\n2. **同分支平均**　'+interpret(*EFFECTS[1])+interpret(*EFFECTS[2])
          +'\n3. **默认模型**　'+('四个候选均未满足预定替换条件，保留 R0。' if main_model=='R0' else interpret(main_model,'R0'))
          +'350K 最高成功率候选为'+' '.join(costs(k) for k in choice['highest_ties']),
          'M25-EMA 相对 R0 少了 26 辆事故车，但无事故超时增加 36 辆。中短途成功增加 25 辆，长途成功减少 35 辆。'
          f"长途事故从 {value('R0','incident_n','long'):.0f} 辆增至 {value('M25_ema','incident_n','long'):.0f} 辆，"
          f"长途无事故超时从 {value('R0','dnf_n','long'):.0f} 辆增至 {value('M25_ema','dnf_n','long'):.0f} 辆。"
          f"中短途事故减少 {value('R0','incident_n','short')-value('M25_ema','incident_n','short'):.0f} 辆，抵消了长途事故的增加。"
          '按全车无事故到达率比较，'
          '三节点均值高出 0.13 个百分点，350K 低 0.22 个百分点，且仅 fixed 在终点提高。'
          '345K 的 92.46% 仅描述中途表现，不用于替换预定终点。',
          '筛选要求无事故到达超过 4,138、事故至多 268、首出界至多 91、长途成功至少 834。达标者按成功数排序，同分优先 A0，再优先 raw。'
          'R0 为 330K，四候选均为 350K。长途初距至少 100 m。事故和到达同帧计事故，任意碰撞与任意出界可重叠。',
          '**下一步建议**　固定 R0 和 M25-EMA 350K，在未参与选择的场景上配对复评，优先核实长途事故和无事故超时是否同时增加。'
          '本次三套均有历史评估记录，只有 Seed 1，不能从本轮择优结果推断跨种子或新场景泛化。',
          '## 配对结果',
          '各套固定 256 个场景。按集合、场景和车辆 ID 配对，每套按场景整组重采样 20,000 次，所有模型和节点共用索引。'
          '下表为无事故到达率差及 95% 区间，单位为百分点。三套合计按车辆等权描述。',
          table(['350K 对照',*SETS],[[title(a)+' − '+title(b),*[interval(a,b,c) for c in SETS]]
              for a,b in (*EFFECTS,*[(k,'R0') for k in CANDS])]),
          table(['合计对照','成功净增','终点差 pp','三点均差 pp','救回 / 损失','事故','首出界','无事故超时','长途净增','中短途净增','提示'],
              [comparison(a,b) for a,b in (*EFFECTS,*[(k,'R0') for k in CANDS])]),
          '采集对照覆盖从共同 D 300K 起的 50K 更新，无法单独识别在 330K 之后切换采集器的效果。'
          'EMA 半衰期 2,000 次更新，训练只用 raw。三点取 340K、345K、350K 等权平均。'
          '救回指从事故或无事故超时变为无事故到达，损失为反向变化。',
          table(['策略','340K','345K','350K','极差 pp','相邻车辆翻转均值'],[
              [title(k),*[f"{float(swings['pooled','all',k][col]):.2f}%" for col in ('safe_340','safe_345','safe_350')],
               f"{float(swings['pooled','all',k]['range_pp']):.2f}", f"{float(swings['pooled','all',k]['flip_mean_pct']):.2f}%"]
              for k in CANDS]),
          '两个分支的 EMA 都提高了 350K 成功率，各自三套区间均高于零。三节点的极差与相邻翻转比例也都减小，'
          '这只描述本段推理表现，不能由此断言训练更稳定。分场景集方向、历史差异、同分支 EMA 相对 raw 及安全区间见[闭环附表](reports/driving.md)。',
          '## 训练和 EMA 核对',
          table(['路径','本轮更新','本轮车辆步','累计车辆步','累计规划调用 / 替换','累计采样替换转移','累计训练 / 规划秒','EMA 更新秒','新增评估秒'],
                [[g,f"{r['current']['counts']['new_updates']:,}",f"{r['current']['counts']['new_agent_transitions']:,}",
                  f"{c['counts']['new_agent_transitions']:,}",f"{c['collection']['calls']:,} / {c['collection']['changed']:,}",
                  f"{c['sampling']['combined']['changed_fraction']:.3%}",f"{c['timing']['train_seconds']:.1f} / {c['timing']['planning_seconds']:.1f}",
                  f"{c['timing']['ema_seconds']:.2f}",f"{r['evaluation']['total_seconds']:.1f}"] for g,r in tr.items() for c in [r['cumulative']]]),
          'EMA 仅覆盖实际可训练的物理与行为编码器及策略。330K 在独立进程验证动作一致性，340K 首次 EMA 闭环逐键比对加载值与 shadow 后复用同分支 330K 观测。'
          '表中参数差、动作差为 340K 相对 raw 的 L2 范数。每组 350K 导出后用默认加载器复读，动作最大差均为 0。',
          table(['路径','核对张量','观测数','330K 动作最大差','编码器','Actor','动作均值','动作 P95','动作变化车辆'],checks),
          '采集、抽样分母和计时详见[训练附表](reports/training.md)。[配置](configs/experiment.json) · [逐车结果](tables/vehicles.csv) · [逐车转移](tables/vehicle_transitions.csv) · [配对区间](tables/paired.csv) · [筛选](tables/selection.json) · [加载核对](tables/deployment.json)',
          '## 权重与运行',
          table(['路径','原始权重','EMA 推理权重','完整恢复档'],[[g,*[f"[{Path(p).name}]({Path(p).relative_to(ROOT)})" for p in (rec['raw'],rec['ema'],rec['resume'])]] for g,rec in deploy['checkpoints'].items()]),
          '推理时调用 eval04.load_policy 读取推荐文件，全车默认偏好，使用确定性均值，不启用 MPPI。继续训练只能使用 raw 完整断点。'
          '重入命令会检查队列锁，复用已完成的训练和相符的评估缓存。',
          f"~~~bash\ncd {ROOT}\nCUDA_VISIBLE_DEVICES=0 ./launch.sh\n~~~",
          '单组恢复可运行 `./run.sh train04.py --group M25` 或 `./run.sh train04.py --group A0`。'
          '仅重建统计可依次运行 `./run.sh stats04.py`、`./run.sh stats04training.py` 和 `./run.sh report04.py`。']
    dest=ROOT/'REPORT.md'
    tmp=dest.with_suffix('.md.tmp')
    tmp.write_text('\n\n'.join(text)+'\n')
    tmp.replace(dest)
    print('REPORT',dest,main_model)


if __name__=='__main__':
    main()
