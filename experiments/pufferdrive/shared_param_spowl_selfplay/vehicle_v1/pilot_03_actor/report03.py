"""Assemble the report from the checked evaluation and training tables."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SETS = ('fixed', 'independent', 'fresh')
GROUPS = ('R0', 'R1')


def read(path):
    return json.loads((ROOT/path).read_text())


def rows(name, *columns):
    with (ROOT/'tables'/f'{name}.csv').open(newline='') as src:
        data = [r for r in csv.DictReader(src) if r['population'] == 'all']
    table = {tuple(r[k] for k in columns): r for r in data}
    assert len(table) == len(data)
    return table


def main():
    cfg = read('configs/experiment.json')
    cal = read('configs/calibration.json')
    decision = read('tables/selection.json')
    training = read('tables/training.json')
    probes = sorted((ROOT/'R1/logs').glob('aux-*.json'))
    aux_rows = [(p, read(p)) for p in probes]
    initial = [(p,a) for p,a in aux_rows if a['restored_at']==310000 and 'step' in a]
    aux_path, obs = initial[-1]
    assert obs['objectives']=='objective03.objectives' and obs['alpha']==cal['alpha']
    assert obs['active_count']>0 and obs['actual_dloss_daux']>0
    binding_path = Path('reports/R1_binding_restore_320k.json')
    replay_check = ''
    if (ROOT/binding_path).is_file():
        b = read(binding_path)
        assert b['pass'] and b['restored_at']==320000 and b['added_updates']==b['added_world_steps']==0
        assert all(b[k]==obs[k] for k in ('learner','update','objectives','bound_to_live_learner','alpha'))
        replay_check = f'[320K 完整断点复载]({binding_path})确认仍绑定同一辅助目标，仅读取恢复状态，未执行额外更新或仿真。'
    assert cal['pass'] and cal['parent'] == cfg['parent'] and cal['alpha'] == cfg['alpha']
    assert Path(decision['checkpoint']).is_file()
    assert sum(training[g]['counts']['new_updates'] for g in GROUPS) == cfg['total_formal_updates'] == 40000
    for g in GROUPS:
        ck = ROOT/g/'checkpoints'
        assert (ck/'final.pt').samefile(ck/'step-00330000.pt')
        for k in (320000,330000):
            assert (ck/f'resume-{k:08d}.pt').stat().st_size > 0
        with (ROOT/g/'logs/milestones.jsonl').open() as src:
            marks = [json.loads(r) for r in src if r.strip()]
        assert [(m['step'],m['inner']) for m in marks] == [(315000,8),(320000,16),(325000,8),(330000,16)]
        assert all(m['step']==m['actor']==m['readout'] and Path(m['path']).is_file() for m in marks)
    with (ROOT/'tables/evaluation_index.csv').open(newline='') as src:
        results = [r for r in csv.DictReader(src) if r['group'] in GROUPS]
    assert len(results) == 12
    assert {(r['group'],int(r['step']),r['cohort']) for r in results} == {
        (g,s,c) for g in GROUPS for s in cfg['evaluation_steps'] for c in (SETS if s==330000 else ['fixed'])}
    metrics = rows('metrics','cohort','label')
    intervals = rows('paired','cohort','label','metric')
    trans = rows('transitions','cohort','label')
    def paired(c,e):
        v = intervals[c,e,'safe']
        return '{:+.2f} [{:+.2f}, {:+.2f}]'.format(*(float(v[k]) for k in ('difference','low','high')))
    def rate(c,group):
        v = metrics[c,group]
        return f"{float(v['safe_n']):,.0f}/{int(v['n']):,} ({float(v['safe']):.2f}%)"
    preface = (ROOT/'reports/driving.md').read_text().split('## 分场景集的终点结果')[0].rstrip()
    text = [preface, '', '## 默认 Actor 闭环', '',
        '评估关闭规划，三套各 256 个场景。首生机动车按场景集、场景 ID 和车辆 ID 配对。'
        '同帧发生事故并到达计事故。首碰撞与首出界互斥，任意碰撞与任意出界可重叠。长途起点距目标至少 100 m。'
        '救回指从事故或无事故超时转为无事故到达，损失为反向变化。', '',
        '|场景集|T1A 310K|R0 330K|R1 330K|R1−R0 救回 / 损失|',
        '|---|---:|---:|---:|---:|']
    for c in SETS:
        t = trans[c,'R1-R0']
        text.append('|'+'|'.join([c,*[rate(c,g) for g in ('T1A',*GROUPS)],
            f"{float(t['rescued']):.0f} / {float(t['lost']):.0f}"])+'|')
    text.extend(['', '无事故到达率的配对差及 95% 区间以百分点表示，每套分别按场景重采样 20,000 次。'
        '末三均值在同一场景抽样内平均 320K、325K、330K 三个节点。', '',
        '|场景集|R1−R0|R0−T1A|R1−T1A|','|---|---:|---:|---:|'])
    for c in (*SETS,'fixed_last3'):
        text.append('|'+'|'.join(['fixed 末三均值' if c=='fixed_last3' else c, *[
            paired(c,e) for e in ('R1-R0','R0-T1A','R1-T1A')]])+'|')
    a, b = [float(metrics['fixed_last3',g]['safe']) for g in GROUPS]
    span = [intervals[c,'R1-R0','safe'] for c in SETS]
    cross = sum(float(v['low'])<=0<=float(v['high']) for v in span)
    t = trans['pooled','R1-R0']
    x,y = [metrics['pooled', g] for g in GROUPS]
    def change(field):
        return float(y[field])-float(x[field])
    effect = ('三个终点的区间均低于零。' if all(float(v['high'])<0 for v in span)
              else f'三套终点中有 {cross} 套的 R1−R0 区间包含零。')
    text.extend(['', f"同预算 R1−R0 为 {change('safe'):+.2f} 个百分点。{effect}"
        f"与 R0 相比，无事故超时净变化 {change('dnf_n'):+.0f} 辆，事故净变化 {change('incident_n'):+.0f} 辆。"
        f"逐车看，R0 的成功车辆中有 {float(t['safe_to_dnf']):.0f} 辆在 R1 无事故超时，"
        f"{float(t['safe_to_incident']):.0f} 辆转为事故。反方向分别救回 {float(t['dnf_to_safe']):.0f} 辆和 "
        f"{float(t['incident_to_safe']):.0f} 辆。两组平均车速分别为 {float(x['speed']):.2f} 和 {float(y['speed']):.2f} m/s。"
        "超时增加伴随车速下降，尚不能由此确定原因。", '',
        f'固定集末三节点 R0 平均 {a:.2f}%，R1 平均 {b:.2f}%。'
        '末三均值的配对区间包含零，无法据此确认稳定差距或等效。合计按车等权描述，三套均有历史评估记录，仅有 Seed 1。'
        '与 T1A 的比较包含继续训练的影响。', '',
        '[各节点、分层与完整区间](reports/driving.md) · [逐车结果](tables/vehicles.csv) · '
        '[逐车转移](tables/vehicle_transitions.csv) · [配对差](tables/paired.csv) · [筛选依据](tables/selection.json)', '',
        '## 训练和恢复', '',
        f"各支独立从同一 T1 完整断点新增 20,000 次更新。两支延续混合采集，训练时新场景以 25% 概率选中。"
        f"R0 沿用原 D。R1 仅在 Actor 收益项中加入真实编码上合法且事故前状态的无事故到达概率目标，α 固定为 {cal['alpha']:.9f}。"
        f"独立校准有效 {cal['valid_batches']}/{len(cal['batches'])} 批，α=0 时动作、损失及 Actor 梯度最大差为 "
        f"{max(r[k+'_max_difference'] for k in ('action','loss','grad') for r in cal['batches']):g}。"
        '315K 和 325K 权重均在批内第 8 次更新后写出。', '',
        f"R1 的正式更新器为 `{obs['update']}`，实际调用 `{obs['objectives']}`。"
        f"第 {obs['step']:,} 次更新有 {obs['active_count']:,} 个有效状态，aux 为 {obs['aux']:.8f}，"
        f"α×aux 为 {obs['alpha_times_aux']:.8f}，PID 归一化后贡献 {obs['joint_loss_aux_contribution']:.8f}。"
        f"同一次 Actor 反传实测 ∂L/∂aux 为 {obs['actual_dloss_daux']:.8f}，理论值为 {obs['expected_dloss_daux']:.8f}。"
        f"[正式记录]({aux_path.relative_to(ROOT)})。"
        + replay_check, '',
        '|组|抽中 / 新回合|规划车帧 / 实际替换|新增车辆交互|训练分钟|330K 文件|',
        '|---|---:|---:|---:|---:|---|'])
    for g in GROUPS:
        r = training[g]
        c = r['collection']
        text.append(f"|{g}|{c['selected']} / {c['new_scenes']}|{c['calls']:,} / {c['changed']:,}|"
            f"{r['counts']['new_agent_transitions']:,}|{r['timing']['train_seconds']/60:.1f}|"
            f"[Actor 权重]({g}/checkpoints/final.pt) · [完整断点]({g}/checkpoints/resume-00330000.pt)|")
    text.extend(['','[恢复记录](reports/parent_restore.json) · [校准](configs/calibration.json) · '
        '[配置](configs/experiment.json) · [训练和采集统计](reports/training.md) · [评估索引](tables/evaluation_index.csv)', '',
        '训练与断点续跑共用以下命令。队列有互斥锁，先读取各组自己的完整断点，已完成的训练与匹配的评估会跳过。','',
        '~~~bash', f'cd {ROOT}', 'CUDA_VISIBLE_DEVICES=0 ./launch.sh', '~~~','',
        '单组续跑用 `./run.sh train03.py --group R0` 或 `./run.sh train03.py --group R1`。'
        '核对恢复绑定用 `./run.sh verify_binding03.py`，已有通过记录时仅回读。'
        '仅重建统计时按顺序运行 `./run.sh stats03.py`、`./run.sh stats03training.py` 和 `./run.sh report03.py`。',''])
    path = ROOT/'REPORT.md'
    temp = path.with_suffix('.md.tmp')
    temp.write_text('\n'.join(text))
    temp.replace(path)
    print(path, decision['recommended'], decision['checkpoint'])


if __name__ == '__main__':
    main()
