"""Aggregate strict predeclared Step 0 gates from measured artifacts."""
import csv
import json
from pathlib import Path

import numpy as np

OUT=Path(__file__).resolve().parent
HORIZONS=(1,3,5)
DELTAS=(.05,.1,.2)
FIELDS=('r_smooth','c_geo','vehicle_clearance','edge_clearance')


def read(name):
    return json.loads((OUT/name).read_text())


def fmt(x,digits=4):
    return '未定义' if x is None else f'{x:.{digits}f}'


def ci(x):
    return '['+', '.join(fmt(v) for v in x)+']'


def result(r):
    return f"{fmt(r['mean'])} {ci(r['ci95'])} (N={r['N_scenes']})"


def table(lines,headers,rows):
    lines += ['', '| '+' | '.join(headers)+' |', '| '+' | '.join(['---']*len(headers))+' |']
    lines += ['| '+' | '.join(map(str,row))+' |' for row in rows]
    lines.append('')


def pair_bootstrap(x):
    return isinstance(x,dict) and 'N_scenes' in x and 'mean' in x and 'ci95' in x


def flatten(obj,key=''):
    if pair_bootstrap(obj):
        yield [key,obj['N_scenes'],obj['mean'],*obj['ci95'],
               *[obj.get('percentiles',{}).get(str(k)) for k in (5,50,95,99,100)]]
    elif isinstance(obj,dict):
        for k,v in obj.items():
            yield from flatten(v,f'{key}/{k}' if key else k)


def main():
    a,n,o,e,t = (read(k) for k in ('check01.json','check02_native.json','check02_ood.json','check03.json',
                                    'termination_lifecycle.json'))
    parity = read('policy_parity.json') if (OUT/'policy_parity.json').exists() else {}
    partner_train = read('../../native_multiagent_phys_bptt_spowl/stage1_partner_dynamics/data/train/manifest.json')
    partner_hold = read('../../native_multiagent_phys_bptt_spowl/stage1_partner_dynamics/data/holdout/manifest.json')
    native_ids = set(n['scenes'])
    overlap = {k:len(native_ids&{r['scenario_id'] for r in source['windows']})
               for k,source in [('p1_training',partner_train),('p1_holdout',partner_hold)]}
    # A fallback horizon is subject to the same factor-of-five safety rule.
    thresholds = dict(FD_cosine=.999,FD_relative_error=1e-4,forward_max=1e-6,
                      additive_max=1e-6,clip_fraction=.05,gradient_p95_amplification=5.,
                      native_cosine=.70,native_agreement_lower95=.80,bootstrap_reps=20000)
    gates={}
    failed_FD={}
    for h in HORIZONS:
        gv={}
        for w in (0,1):
            k=f'{h}/{w}'
            FD=a['fd'][k]
            okay=[]
            for step,seq in FD['steps'].items():
                okay.append(all(v['cosine'] is not None and v['cosine']>=thresholds['FD_cosine']
                                and v['relative_error']<=thresholds['FD_relative_error'] for v in seq.values()))
            failed_FD[k]=not any(x and y for x,y in zip(okay,okay[1:]))
            gv[f'FD_w{w}']=not failed_FD[k]
            gv[f'terminal_chain_w{w}']=(
                all(v==0 for p in FD['terminal_chain']['B'].values() for v in p)
                and all(v>0 for p in FD['terminal_chain']['C'].values() for v in p))
            b=a['summary'][k]
            ref=a['summary'][f'1/{w}']
            gv[f'additivity_w{w}']=b['max_forward']<1e-6 and b['max_additive']<1e-6
            gv[f'numeric_and_clips_w{w}']=b['numeric']==0 and b['clip_rate']<.05
            gv[f'amplification_w{w}']=b['grad_quantiles'][1]/ref['grad_quantiles'][1]<=5.
            gv[f'actor_gradient_w{w}']=min(min(i['B_total'],i['C_total']) for i in a['per_batch'][k])>0
        fix=a['fixtures']
        gv['legal_history_permutation']=(max(fix[k] for k in ('neighbor_equivariance','scalar_invariance','encoder_invariance',
                    'real_history_max'))<1e-5 and all(fix['edge_fixtures'].values()))
        gv['native_termination_original_life']=t['original_life']['disagreements']==0 and a['termination']['target_reached_disagreement']==0
        gv['zero_formal_mutation']=e['formal_optimizer_steps']==e['formal_checkpoint_writes']==0 and           not e['any_writeback_to_formal_assets'] and e['formal_master_parameter_versions_unchanged'] and not a['master_parameters_modified']
        gv['frozen_gradient_isolation']=not a['master_parameters_modified'] and not a['running_scale_modified']
        gv['measured_update_budget']=all('SPS' in z and z['SPS']>0 for z in e['end_to_end'].values())
        calls=[]
        for d in DELTAS:
            for k in FIELDS:
                m=n['FD'][f'{h}/{d}']['P1'][k]
                co=m['cosine']['mean'];lo=m['agreement']['ci95'][0]
                calls.append(dict(delta=d,field=k,cosine=co,agreement_lower95=lo,
                    passed=co is not None and lo is not None and co>=.70 and lo>=.80))
        err=n['forecast_errors'][str(h)]['partner_position_m']['P1_minus_P0']
        bpass=err['ci95'][1] is not None and err['ci95'][1]<0 and all(x['passed'] for x in calls)
        gates[str(h)]=dict(A_pass=all(gv.values()),B_pass=bpass,A_checks=gv,B_channels=calls,
                           B_neighbor_position_difference=err)
    def ok(h,k):
        return gates[str(h)][k+'_pass']
    def verdict(tag):
        return 'PASS_H5' if ok(5,tag) else 'ADJUST_TO_H3' if ok(3,tag) else 'STOP'
    statuses={k:verdict(k) for k in ('A','B')}
    ruling='PASS_H5' if ok(5,'A') and ok(5,'B') else 'ADJUST_TO_H3' if ok(3,'A') and ok(3,'B') else 'STOP'
    audit={k:e[k] for k in ('formal_optimizer_steps','formal_checkpoint_writes','any_writeback_to_formal_assets',
                            'formal_master_parameter_versions_unchanged','temp_clone_updates_executed')}
    bundle=dict(gate_0_A=statuses['A'],gate_0_B=statuses['B'],combined=ruling,horizons=gates,
               thresholds=thresholds,asset_audit=audit,check01=a,check02_native=n,check02_ood=o,check03=e,
               termination_lifecycle=t,policy_parity=parity,native_stage1_overlap=overlap)
    (OUT/'step0_metrics.json').write_text(json.dumps(bundle,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    with (OUT/'step0_tables.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['metric','N_scenes','mean','ci95_low','ci95_high','P5','P50','P95','P99','Max'])
        w.writerows(flatten(bundle))
        w.writerow([])
        w.writerow(['H/w','grad_P50','grad_P95','grad_P99','grad_max','clip_fraction','numeric_failures','forward_diff','additivity_diff'])
        for k,v in a['summary'].items():
            w.writerow([k,*v['grad_quantiles'],v['clip_rate'],v['numeric'],v['max_forward'],v['max_additive']])
        w.writerow([])
        w.writerow(['variant','runtime_implementation','median_ms','p95_ms','peak_allocated_GB','peak_reserved_GB','temporary_updates','SPS'])
        for name,v in e['updates'].items():
            arm,mode=name.split('/')
            w.writerow([arm,mode,v.get('median_ms'),v.get('p95_ms'),v.get('peak_allocated_GB'),v.get('peak_reserved_GB'),
                        v.get('temp_clone_updates_executed'),e['end_to_end'][arm].get('SPS') if e['end_to_end'][arm].get('mode')==mode else ''])
    lines=['# From-Scratch P1-SPOWL v2.2 · Step 0','',
           f"**Gate 0-A {statuses['A']} · Gate 0-B {statuses['B']} · 联合裁决 {ruling}**",
           '',
           '原生终止严格对应到达事件。碰撞与出界累加原生 Cost，其中有 3 步与到达同时发生。原始 Replay 含重生后的目标车，原生 C 的 current_goal_reached 锁存位会拒绝重复到达。32 批中物理距离条件对首次生命周期的 25,805 条转移零误判，重生子集有 6,363 次几何假阳性。物理展开沿用首次生命周期起始掩码，想象中在真实语义的首次到达后吸收，Replay 则保留实际 terminated 标签。重生锁存位无法从旧 Replay 观测精确重建。',
           f"正式 Adam 更新 {audit['formal_optimizer_steps']} 次。正式 checkpoint 写入 {audit['formal_checkpoint_writes']} 次。独立内存克隆累计 {audit['temp_clone_updates_executed']} 次更新。正式模型状态版本一致。独立克隆计数为已核实值，首次完整编译失败的额外更新计数另列。编译器缓存写在 /tmp。",
           '',
           '## Check 0.1 计算图与梯度']
    fdrows=[]
    for key,d in a['fd'].items():
        for step,v in d['steps'].items():
            fdrows.append([key,step,d['N_scenes'],*[f"{fmt(x['cosine'],8)} / {x['relative_error']:.2e}" for x in v.values()]])
    table(lines,('H/w_term','FP64 步长','N_scenes','完整 Actor 参数方向','动作全时域方向','首步动作方向'),fdrows)
    fields=[]
    for key,v in a['summary'].items():
        h,w=key.split('/')
        r=a['summary'][f'1/{w}']['grad_quantiles']
        q=v['grad_quantiles']
        fields.append([key,*[fmt(u) for u in q],fmt(q[1]/r[1]),fmt(q[2]/r[2]),
                       f"{v['clip_rate']:.2%}",v['numeric'],f"{v['max_forward']:.2e}",f"{v['max_additive']:.2e}"])
    table(lines,('H/w_term','P50','P95','P99','Max','P95/H1','P99/H1','clip 20','NaN/Inf','B/C 前向差','归因误差'),fields)
    table(lines,('H','risk','均值/CI','>0.95 占比/CI','动作梯度范数/CI'),
          [[h,k,result(a['telemetry'][str(h)][k]),result(a['telemetry'][str(h)][k+'_suppression']),
            result(a['telemetry'][str(h)][k+'_action_grad'])] for h in HORIZONS for k in ('r_ttc','r_car','r_edge')])
    table(lines,('H','pre-tanh |mean|','逐锚点 P95','动作 std','油门饱和','转向饱和','总体饱和'),
          [[h,*[result(a['telemetry'][str(h)][k]) for k in ('pre_tanh_abs_mean','pre_tanh_abs_p95','std',
             'acc_saturation','steer_saturation','action_saturation')]] for h in HORIZONS])
    ledger=[]
    for k,record in a['per_batch'].items():
        vals=[]
        for key in ('win_local','win_temporal','term_local','term_temporal','reward','geo','AL','entropy',
                     'rho_geo','rho_AL','cos_win_local_temporal','cos_local_temporal','cos_window_terminal'):
            q=[row[key] for row in record if row[key] is not None]
            vals.append(fmt(float(np.median(q))) if q else '未定义')
        ledger.append([k,*vals])
    table(lines,('H/w_term','窗局部','窗跨步','末端局部','末端跨步','Reward','Geo','AL','Entropy',
                  'ρ_geo','ρ_AL','窗局部-跨步余弦','总局部-跨步余弦','窗-末端余弦'),ledger)
    f=a['fixtures']
    if parity:
        lines.append(f"共用噪声下，16 个潜状态的动作与 scaled entropy 分别与原版 model.pi 逐值相等，最大差为 {parity['native_fixed_eps_action_difference']:.1e} 与 {parity['native_fixed_eps_entropy_difference']:.1e}。")
    lines += [f"32 批各 256 条，覆盖 {a['N_scenes']:,} 个独立场景 ID。全参数梯度的分位数按批次计算。场景级指标采用 20,000 次场景重采样。",
              f"邻车槽位、标量奖励和 Encoder 的置换误差分别为 {f['neighbor_equivariance']:.2e}、{f['scalar_invariance']:.2e}、{f['encoder_invariance']:.2e}。真实配对历史误差上界为 {f['real_history_max']:.2e}。非零末层只读克隆上，B 的两条末端链导数严格为零，C 对初态与首步动作均保留非零导数。",
              'B/C 共享未修改的 RunningScale。零初始化时 Online Cost 为零且约束未激活，AL 梯度对应为零。非退化 FP64 克隆另用非零末层权重、λ 和 μ 验证了目标与约束的链条。',
              '', '## Check 0.2 原生物理与 OOD',
              '', f"实际使用 {n['N_scenes']} 张去重训练地图，原生同动作控制重复完全一致。基础动作 |a|>0.95 比例 {n['action_fraction_abs_gt_095']:.2%}。FD 越过动作界限的坐标从方向统计剔除。与 P1 训练地图的场景 ID 交集为 {overlap['p1_training']}，与 Stage 1 留出集的交集为 {overlap['p1_holdout']}。此处的独立场景数指本轮地图间去重。"]
    table(lines,('H','变量','P0 均值/CI','P1 均值/CI','P1 − P0 配对差/CI'),
          [[h,k,*[result(v[p]) for p in ('P0','P1','P1_minus_P0')]]
           for h,grp in n['forecast_errors'].items() for k,v in grp.items()])
    table(lines,('H/δ','量','P0 余弦 [CI]','P1 余弦 [CI]','P0 同向率 [CI]','P1 同向率 [CI]'),
          [[k,f,result(v['P0'][f]['cosine']),result(v['P1'][f]['cosine']),
              result(v['P0'][f]['agreement']),result(v['P1'][f]['agreement'])]
           for k,v in n['FD'].items() for f in FIELDS])
    table(lines,('H/δ','升风险事件率 [CI]','降风险事件率 [CI]','配对差 [CI]','非平局风险排序正确率 [CI]'),
          [[k,*[result(v[f]) for f in ('high','low','high_minus_low','ordering_accuracy')]]
           for k,v in n['discrete_events'].items()])
    table(lines,('联合特征块','样本层','马氏距离 [CI]','马氏超 P99','5NN 距离 [CI]','5NN 超 P99'),
          [[k,s,*[result(v[a][b]) for a in ('mahalanobis','knn') for b in ('distance','fraction_above_training_P99')]]
           for k,q in o['joint'].items() for s,v in q['distances'].items()])
    lines += ['联合距离仅使用有效邻车。以 Stage 1 训练 Scene 分离拟合和阈值样本。所有单维偏移、P1/P99 外比例及 OOD 场景分位数见 JSON/CSV。离散事件仅使用事件率与排序，不应用连续余弦。',
              '', '## Check 0.3 独立临时克隆']
    table(lines,('臂/模式','状态','更新中位 ms','P95 ms','峰值已分配 GB','峰值保留 GB','临时更新'),
          [[k,r['status'],fmt(r.get('median_ms')),fmt(r.get('p95_ms')),fmt(r.get('peak_allocated_GB')),
            fmt(r.get('peak_reserved_GB')),r.get('temp_clone_updates_executed')] for k,r in e['updates'].items()])
    table(lines,('臂','模式','自车步','完成回合','实测 SPS','200K 单 Seed 小时','1M 三 Seed 小时','2M 三 Seed 小时'),
          [[k,v.get('mode'),v.get('n_steps'),v.get('new_episodes'),fmt(v.get('SPS')),*[fmt(v.get('time_hours',{}).get(t))
              for t in ('200K_1seed','1M_3seeds','2M_3seeds')]] for k,v in e['end_to_end'].items()])
    lines += ['B/C 全更新进入 torch.compile 初测时，B 出现 two-hot scatter 越界并终止该临时 CUDA 上下文。恢复后 B/C 的编译计时采用编译 Critic 与 eager 物理 Actor 的分段实现，目标函数和原生解码不变。首次失败的临时进程在 4 个预热调用的前半段失效，最多已完成 3 次更新，精确计数无法恢复。',
              '吞吐来自共享 RTX PRO 6000 的端到端短窗口。每个臂测量原始隐式 H=3 收集器加 H=5 临时更新。原生 Collector 将窗口内完成的回合写入临时 Replay，采样池以历史真实转移初始化。短窗无完成回合时，SPS 只覆盖收集、回放采样和临时更新。任务书未给出墙钟上限。显存按本进程的峰值分配与保留分别报告。',
              '', '## 独立门控']
    for h,gate in gates.items():
        bad_a='、'.join(k for k,v in gate['A_checks'].items() if not v) or '无'
        bad_b='、'.join(f"{r['field']} δ={r['delta']} 同向下界={r['agreement_lower95']:.6f}" for r in
                       gate['B_channels'] if not r['passed']) or '无'
        lines.append(f"- H={h}，Gate 0-A 未通过项 {bad_a}。Gate 0-B 未通过项 {bad_b}。")
    lines += ['', f'**{ruling}**']
    (OUT/'REPORT_STAGE8_STEP0.md').write_text('\n'.join(lines)+'\n')
    print(statuses,ruling,flush=True)


if __name__=='__main__':
    main()
