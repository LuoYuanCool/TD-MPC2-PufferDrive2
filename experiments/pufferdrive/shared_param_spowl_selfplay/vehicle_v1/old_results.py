"""Read archival CSVs and M4 raw collision records. No simulator imports."""
from collections import Counter
import csv
import numpy as np
from manifest import COHORTS, M4, SHARED, freeze, freeze_csv, inventory

GROUPS = [g + str(s) for s in (1, 2, 3) for g in ('B', 'D')]


def rows(path):
    with path.open() as f:
        yield from csv.DictReader(f)


def key(row):
    return row['scenario_id'], int(row['track_id'])


def yes(v):
    assert v in ('True', 'False', '0', '1')
    return v in ('True', '1')


def summarize(records, group, cohort, source, prefix=''):
    def flags(k):
        return np.array([yes(r[prefix+k]) for r in records])
    def nums(k):
        return np.array([r[prefix+k] for r in records],dtype=np.float64)
    safe, hit, dnf = map(flags, ('safe_success', 'incident', 'dnf'))
    assert np.all(safe.astype(int) + hit + dnf == 1)
    assert np.all(hit == (flags('collision') | flags('offroad')))
    n = len(safe)
    task = np.array([float(r['start_goal_distance']) for r in records])
    targets = np.array([yes(r['is_target']) for r in records])
    long_trip, outside = task>=100, task>=2
    km = nums('distance_m').sum()/1000
    ncol, noff = [int(nums(k+'_events').sum()) for k in ('collision', 'offroad')]
    return dict(archive=source, cohort=cohort, group=group, n=n, safe=int(safe.sum()),
                incident=int(hit.sum()), clean_timeout=int(dnf.sum()), collision=int(flags('collision').sum()),
                offroad=int(flags('offroad').sum()), safe_rate=safe.mean(), incident_rate=hit.mean(),
                clean_timeout_rate=dnf.mean(), collision_rate=flags('collision').mean(),
                offroad_rate=flags('offroad').mean(), long_n=int(long_trip.sum()),
                long_safe=int(safe[long_trip].sum()), long_safe_rate=safe[long_trip].mean(),
                designated_n=int(targets.sum()), designated_safe=int(safe[targets].sum()),
                outside_n=int(outside.sum()), outside_safe=int(safe[outside].sum()),
                designated_outside_n=int((targets&outside).sum()),
                designated_outside_safe=int(safe[targets&outside].sum()), km=km,
                collision_segments=ncol, offroad_segments=noff, segments_per_km=(ncol+noff)/km,
                mean_speed_mps=nums('average_speed').mean(), completion=nums('route_completion').mean(),
                long_stationary_rate=flags('long_stationary').mean() if not prefix else 'unknown',
                primary_collision_partner='unknown' if not prefix else 'see old_m4_partners.csv')


def collision_segments(cohort, group, mode, template, tracks, slots):
    # M4 retained partner IDs only for fast-replay primary contacts.
    # The fixed B1/D1 M1 cache has complete contact flags keyed by map, track, tick for O0.
    root = M4/'rollouts'/f'{cohort}_{group}'
    with np.load(root/(mode+'.npz'),allow_pickle=False) as z:
        t, mid, tid, typ, event, partners = (z[k] for k in ('tick','map_id','track_id','ego_type','event','partner'))
        starts = (event==1) & ((t==0) | (np.roll(event,1)!=1)) & (typ==1)
        lookup = {(int(mid[i]),int(tid[i]),int(t[i])):int(partners[i]) for i in np.flatnonzero(starts)}
    assert len(lookup)==template['collision_segments']
    source = 'primary_fast_replay_only'
    if mode=='O0' and cohort=='fixed' and group in ('B1', 'D1'):
        source = 'M1_full_contact'
        with np.load(M4.parent.parent/'cpu_m123'/f'fixed_{group}.npz',allow_pickle=False) as z:
            t,mid,tid,event,hit = (z[k] for k in ('tick','map_id','track_id','event','contact'))
            covered = set()
            for i in np.flatnonzero(event==1):
                k = int(mid[i]), int(tid[i]), int(t[i])
                if k not in lookup:
                    continue
                covered.add(k)
                chosen, = np.nonzero(hit[i]==2)
                if len(chosen):
                    assert len(chosen)==1
                    partner = slots[(k[0], int(chosen[0]))]
                    assert lookup[k] in (-1,partner)
                    lookup[k] = partner
            assert set(lookup)==covered
    by_type = Counter()
    for (m,_,_), partner in lookup.items():
        if partner==-1:
            by_type['unknown'] += 1
            continue
        kind = tracks[(m,partner)]
        by_type[{1:'vehicle', 2:'pedestrian', 3:'cyclist'}.get(kind,'other')] += 1
    return dict(cohort=cohort, group=group, mode=mode, source=source,
                n_segments=len(lookup), **{k:by_type[k] for k in ('vehicle','pedestrian','cyclist','other','unknown')})


def collect():
    official, missing, cpu, contacts = [], [], [], []
    for cohort in COHORTS:
        agents = [r for r in inventory(cohort) if r['role']!='0']
        keys = {key(r) for r in agents if r['ego_type']=='1' and r['role']=='1'}
        slots = {(int(r['map_id']),int(r['slot'])):int(r['track_id']) for r in agents}
        tracks = {(int(r['map_id']),int(r['track_id'])):int(r['ego_type']) for r in agents}
        for g in GROUPS:
            for arch in ('C_v12','C_v13'):
                base = SHARED/arch
                d = base/g/'evaluations' if cohort=='fixed' else base/cohort/g
                p = d/'300000/default_actor_all_vehicles.csv'
                if not p.is_file():
                    missing.append((cohort, g, arch))
                    continue
                ss = [r for r in rows(p) if key(r) in keys]
                assert len(ss)==len(keys) and {key(r) for r in ss}==keys
                official.append(summarize(ss, g, cohort, arch))
            old = M4/'rollouts'/f'{cohort}_{g}'/'cars.csv'
            ss = [r for r in rows(old) if key(r) in keys]
            assert len(ss)==len(keys) and {key(r) for r in ss}==keys
            for mode in ('O0','O1'):
                summary = summarize(ss, g, cohort, 'M4_'+mode, mode+'_')
                cpu.append(summary)
                contacts.append(collision_segments(cohort, g, mode, summary, tracks, slots))
    return official, missing, cpu, contacts


def report(official, missing, cpu, contacts):
    table = ['# 旧环境受控机动车子集', '',
             '读取 300K 正式归档，按 M4 清单中 role=1 且 ego_type=1 的 scenario_id 和 track_id 匹配首生。'
             '旧环境中的行人和骑行者可能曾由策略控制，成绩仅作历史参照。事故指首生中至少一次碰撞或出界，'
             '与无事故到达、无事故超时构成互斥结局。', '',
             '|版本|集|模型|车辆|无事故到达|事故|无事故超时|碰撞|出界|长途无事故到达|事故段/km|车速 m/s|长停|',
             '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in official:
        table.append('|{archive}|{cohort}|{group}|{n}|{safe_rate:.2%}|{incident_rate:.2%}|{clean_timeout_rate:.2%}|'
                     '{collision_rate:.2%}|{offroad_rate:.2%}|{long_safe}/{long_n}|{segments_per_km:.3f}|'
                     '{mean_speed_mps:.3f}|{long_stationary_rate:.2%}|'.format(**r))
    table += ['', '成绩、逐项分母及缺失字段见 old_official_300k.csv。正式归档未存碰撞对方身份，标记为未知。']
    for arch in ('C_v12','C_v13'):
        absent = [f'{c}/{g}' for c,g,v in missing if arch==v]
        if absent:
            table += ['', f'{arch} 300K 缺失 {len(absent)} 个归档。'+'、'.join(absent)+'。']
    table += ['', '## M4 既有 CPU 回放', '',
              '单列 M4 O0 原始与 O1 全速回放，未重跑。每一碰撞连续段取首帧的原生主碰撞对象。'
              '固定集 O0 的 B1、D1 使用 M1 已存原生接触槽，与 M4 按地图、轨迹、帧号匹配。'
              '其余 M4 档案仅能识别主碰撞对象为原回放且速度至少 1 m/s 的接触，其余记为未知。'
              '不可把这些对象类型回填到正式评估。详见 old_m4_300k.csv 与 old_m4_partners.csv。', '',
              '|集|模型|模式|碰撞段|机动车|行人|骑行者|其他|未知|', '|---|---|---|---:|---:|---:|---:|---:|---:|']
    for r in contacts:
        table.append('|{cohort}|{group}|{mode}|{n_segments}|{vehicle}|{pedestrian}|{cyclist}|{other}|{unknown}|'.format(**r))
    return '\n'.join(table)+'\n'


if __name__=='__main__':
    official, missing, cpu, contacts = collect()
    freeze_csv('old_official_300k', official)
    freeze_csv('old_m4_300k', cpu)
    freeze_csv('old_m4_partners', contacts)
    freeze('OLD_MOTOR.md', report(official, missing, cpu, contacts))
    print('official', len(official), 'absent', len(missing), 'M4', len(cpu))
