"""Summarize logged updates and match completed evaluations using scenario and native track IDs."""
import csv
import json
import math
from collections import defaultdict
from statistics import mean
from pathlib import Path

from paired_results import ROOT, compare, read_vehicles, write_json, write_rows

OUT = ROOT / "analysis/decline"
F = ("reward_q_mean reward_q_p05 reward_q_p95 pi_scale pi_loss pi_entropy g_R g_C_raw "
     "g_C_weighted grad_ratio_rho_g cos_gR_gC cost_batch ema_cost c_emp d_k I lambda_pid lambda_eff beta "
     "reward_loss value_loss consistency_loss cost_loss cost_value_loss termination_loss").split()
GRAD = set("g_R g_C_raw g_C_weighted grad_ratio_rho_g cos_gR_gC".split())


def telemetry():
    records, epochs = [], []
    for br, where in [('C_v4', ROOT.parent/'C_v4'), *[(b,ROOT/b) for b in ('prefix','A','B','C')]]:
        by = defaultdict(list)
        with (where/'logs/training.jsonl').open() as stream:
            for line in stream:
                if not line.endswith('\n'): continue
                row = json.loads(line)
                k = int(row["gradient_updates"])
                if k <= 0: continue
                values = {}
                for key in F:
                    if key == 'c_emp':
                        values[key] = (row.get('empirical') or {}).get('c_emp')
                    else:
                        values[key] = (row['grad_diag'] if key in GRAD else row['metrics']).get(key)
                    if values[key] is not None and not math.isfinite(values[key]):
                        raise ValueError((br,k,key))
                records.append(dict(branch=br, step=k, **values))
                by[(k-1)//20000].append((k,values))
        for group, items in sorted(by.items()):
            end = (group+1)*20000
            out=dict(branch=br, start_exclusive=end-20000,end_inclusive=end,
                     logged_through=items[-1][0],complete=items[-1][0]==end,n_logs=len(items))
            for key in F:
                v=[vals[key] for _,vals in items if vals[key] is not None]
                out[key]=mean(v) if v else None
            out['n_epoch_gradratio_above1']=sum(v['grad_ratio_rho_g']>1 for _,v in items)
            out['max_weighted_cost_grad']=max(abs(v['g_C_weighted']) for _,v in items)
            epochs.append(out)
    write_rows(OUT/'telemetry_20k.csv',epochs)
    write_rows(OUT/'logged_nodes.csv',[r for r in records if r['step'] in (50000,100000,150000,200000,250000,300000)])
    return epochs,records


def outcome(r):
    success = r['success']=='True'
    incident = r['collision']=='True' or r['offroad']=='True'
    if success:return 'accident_arrival' if incident else 'clean_arrival'
    if r['timeout']!='True': raise ValueError("Observed unexpected first-life outcome")
    if incident:return 'accident_timeout'
    if r['entered_3m']=='False':return 'clean_timeout_never_entered3'
    return 'clean_timeout_end2_3' if r['timeout_2_3m']=='True' else 'clean_timeout_entered3_other_end'


def table(header, values):
    return '\n'.join(['| '+' | '.join(header)+' |','|'+'---|'*len(header),
                      *['| '+' | '.join(map(str,v))+' |' for v in values]])


def pairs():
    plans=[('C_v4',ROOT.parent/'C_v4',100000,'prefix',ROOT/'prefix',100000),
           ('prefix',ROOT/'prefix',100000,'B',ROOT/'B',300000)]
    for step in (150000,200000,250000,300000):
        plans.append(('A',ROOT/'A',step,'B',ROOT/'B',step))
    joined=[];results=[];both=[];checks={}
    for n1,p1,k1,n2,p2,k2 in plans:
        name=f'{n1}-{k1}_to_{n2}-{k2}'
        files=[p/'evaluations'/str(k)/'default_actor_all_vehicles.csv' for p,k in ((p1,k1),(p2,k2))]
        a,b=[read_vehicles(f) for f in files]
        # compare verifies one-to-one identities and identical initial conditions.
        delta=compare(files[1],files[0],'all_agents')
        checks[name]=delta
        for metric,estimand in [('success','reached_rate'),('safe_success','safe_success_rate')]:
            switches=defaultdict(list)
            for key,old in a.items():
                new=b[key]
                old_success, new_success = old[metric]=='True', new[metric]=='True'
                direction=('both' if old_success else 'neither') if old_success==new_success else ('lost' if old_success else 'rescued')
                switches[direction].append((old,new))
                if direction in ('lost','rescued'):
                    joined.append(dict(comparison=name,metric=metric,direction=direction,scenario_id=key[0],track_id=key[1],
                        map_id=old['map_id'],is_target=old['is_target'],start_m=old['start_goal_distance'],
                        old_outcome=outcome(old),new_outcome=outcome(new),
                        **{f'{label}_{field}':r[field] for label,r in (('old',old),('new',new)) for field in
                           ('average_speed','distance_m','entered_3m','end_goal_distance','longest_stationary_s','stationary_frames','route_completion','ddr_v3_return','native_return')}))
            counts={key:len(switches[key]) for key in ('both','lost','rescued','neither')}
            m=delta['metrics'][estimand]
            results.append(dict(comparison=name,metric=metric,**counts,delta_pp=m['delta'],ci_low=m['ci95'][0],ci_high=m['ci95'][1]))
            for direction,i in (('lost',1),('rescued',0)):
                group=switches[direction]
                for cls in ('clean_arrival','accident_arrival','clean_timeout_never_entered3','clean_timeout_end2_3','clean_timeout_entered3_other_end','accident_timeout'):
                    count=sum(outcome(row[i])==cls for row in group)
                    both.append(dict(comparison=name,metric=metric,direction=direction,failed_policy_outcome=cls,count=count,
                                     fraction=count/len(group) if group else None))
    write_rows(OUT/'paired_vehicle_switches.csv',joined)
    write_rows(OUT/'paired_transition_counts.csv',results)
    write_rows(OUT/'paired_failures.csv',both)
    write_json(OUT/'paired_driving_metrics.json',checks)
    return results,both


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    epochs,records=telemetry()
    results,splits=pairs()
    rows=[(r['comparison'],r['metric'],r['both'],r['lost'],r['rescued'],r['neither'],f"{r['delta_pp']:+.2f} [{r['ci_low']:+.2f}, {r['ci_high']:+.2f}]") for r in results]
    contents=['## 同车结局变化', '',table(['旧 → 新','口径','均成功','仅旧成功','仅新成功','均失败','新减旧，百分点 [95% CI]'],rows),'',
              '所有组用 256 张地图的 1,802 辆首生车，按 scenario_id 和 track_id 配对，并核对起点。success 表示到达，safe_success 还要求整个首生无碰撞无出界。区间由同一批场景配对重采样 20,000 次得到。','',
              '以下只统计原先到达、现在未到达的车辆，逐车身份及其反向变化已单独保存。','']
    lost=defaultdict(dict)
    for r in splits:
        if r['metric']=='success' and r['direction']=='lost':
            lost[r['comparison']][r['failed_policy_outcome']]=r['count']
    contents.append(table(['旧 → 新','无事故超时，全程未进3m','无事故超时，终点2–3m','无事故超时，进过3m后离开','事故超时'],
                    [(comp,*(r[k] for k in ('clean_timeout_never_entered3','clean_timeout_end2_3','clean_timeout_entered3_other_end','accident_timeout'))) for comp,r in lost.items()]))
    with (OUT/'paired_vehicle_switches.csv').open(newline='') as stream:
        lost_rows = list(csv.DictReader(stream))
    behavioral = []
    for comp in lost:
        group = [r for r in lost_rows if r['comparison']==comp and r['metric']=='success' and r['direction']=='lost']
        values = []
        for field in ('average_speed','distance_m','ddr_v3_return'):
            values.append(' → '.join(f"{mean(float(r[prefix+'_'+field]) for r in group):.3f}" for prefix in ('old','new')))
        behavioral.append((comp,len(group),*values))
    contents.extend(['','同一辆车从到达变为未到达时，两次完整首生轨迹的均值如下。旧策略的到达会提前结束轨迹，行驶距离要结合用时解释。','',
                     table(['旧 → 新','失去到达车辆','平均速度 m/s','行驶米数','DDR-v3 累计回报'],behavioral),''])
    (OUT/'pairs.md').write_text('\n'.join(contents)+'\n')
    info=['## 训练遥测', '',
          '每 20K 是左开右闭区间，使用该区间已落盘日志点的算术平均；P05/P95 是各日志批奖励 Q 分位数的算术平均。动态经验成本使用 Replay 统计 empirical.c_emp，重复日志沿用最近一次刷新值。A/B 的前 100K 直接读 prefix。Actor entropy 是训练入口实际输出的连续策略熵，允许负值。','']
    subsets=[('价值与 Actor',['reward_q_mean','reward_q_p05','reward_q_p95','pi_scale','pi_loss','pi_entropy']),
             ('Actor 梯度与约束',['g_R','g_C_raw','g_C_weighted','grad_ratio_rho_g','cos_gR_gC','lambda_eff','beta']),
             ('经验成本、预测成本和 PID',['cost_batch','ema_cost','c_emp','d_k','I','lambda_pid']),
             ('模型损失',['reward_loss','value_loss','consistency_loss','cost_loss','cost_value_loss','termination_loss'])]
    for caption, columns in subsets:
        info += [caption,'',table(['组','20K 窗口终点(K)',*columns],
                    [(r['branch'],r['end_inclusive']//1000,*[f"{r[k]:.5g}" if r[k] is not None else '缺失' for k in columns]) for r in epochs if r['end_inclusive']<=300000 and r['complete']]),'']
    (OUT/'telemetry.md').write_text('\n'.join(info))
    print({br:max(r['step'] for r in records if r['branch']==br) for br in set(r['branch'] for r in records)})
if __name__ == '__main__':
    main()
