"""Read-only alignment checks on committed C_v12 first lives. No rollout or optimizer."""
from collections import Counter
import json
import os
from pathlib import Path

from setup_m4 import ROOT, OUT, torch, np, pd, groups
from tensordict import TensorDict
from C_v7.cv7_replay import Replay as TaskReplay, _outcome

STEP = 300000
WARM = 10000
STRIDE = 16
H = 3
GAMMA = .997


def mismatches(results, name, mask):
    results['bad_' + name] += int(np.count_nonzero(mask))


def episode_log(g, first, total, result):
    """Index the same replay_episode assigned by the collector at insertion."""
    records = []
    catalog = pd.read_csv(OUT/'inventory_training_pool.csv',usecols=['map_id','role','track_id','slot','ego_type','scenario_id'],dtype={'scenario_id':str})
    catalog = catalog.loc[catalog.role==1].set_index(['map_id','slot'])
    assert catalog.index.is_unique
    data=[]
    with (ROOT/g/'logs/episodes.jsonl').open() as f:
        for uid, line in enumerate(f):
            row = json.loads(line)
            mismatches(result, 'log_uid', row['replay_episode'] != uid)
            data.append((row['map_id'],row['agent_slot'],row['track_id'],row['life_id'],row['env_id']))
            if first <= uid < total:
                records.append([row[k] for k in ('world_steps','map_id','episode_length','terminated',
                                'truncated','time_limit','success','collision_steps','offroad_steps',
                                'episode_cost','ddr_v4_return','b')] + [row['ddr_v4_terms']['goal'], *row['condition']])
    assert len(records) == total-first and uid+1 == total
    ids = pd.DataFrame(data,columns=['map_id','slot','track_id','life_id','env_id'])
    actual=catalog.reindex(pd.MultiIndex.from_frame(ids[['map_id','slot']])).reset_index()
    mismatches(result,'formal_track', (actual.track_id!=ids.track_id))
    # The collector's life_id is cumulative per environment slot (including
    # non-committed lives). Only scene_life, not life_id, identifies first life.
    mismatches(result,'life_counter',ids.groupby(['env_id','slot']).life_id.diff().le(0)|(ids.life_id<0))
    result['log_pedestrians']=int(actual.ego_type.eq(2).sum())
    result['log_cyclists']=int(actual.ego_type.eq(3).sum())
    return np.asarray(records, dtype=np.float64),actual.iloc[first:total].reset_index(drop=True)


def feedback_log(g, ticks, g0, result):
    # The earliest retained refresh may also contain overwritten lives.
    t, first, count = np.unique(ticks, return_index=True, return_counts=True)
    assert np.all(np.diff(ticks) >= 0) and len(t) > 1
    q = np.add.reduceat(g0.astype(np.float64), first) / count
    p = np.add.reduceat((g0 > 0).astype(np.float64), first) / count
    expected = {int(t[j])-WARM-STRIDE+1: (count[j],q[j],p[j]) for j in range(1,len(t))}
    result['feedback_batches'] = len(expected)
    result['feedback_excluded_earliest_lives'] = int(count[0])
    with (ROOT/g/'logs/feedback.jsonl').open() as stream:
        for line in stream:
            row = json.loads(line)
            if row['at'] not in expected:
                continue
            n, value, rate = expected.pop(row['at'])
            mismatches(result, 'feedback', n != row['new_vehicles'] or
                       not np.isclose(value,row['new_q'],atol=1e-6,rtol=0) or
                       not np.isclose(rate,row['new_rate'],atol=1e-12,rtol=0))
    result['bad_feedback_missing'] = len(expected)


def observation_sample(fields, starts, lengths, capacity, result):
    """Eight systematic blocks of 32 complete lives. Read only these wide observation rows."""
    # This inherited formatter needs only _device. Never initialize a replay, CUDA or a learner.
    formatter = object.__new__(TaskReplay)
    formatter._device = torch.device('cpu')
    result.update(max_abs_speed_error_mps=0., max_goal_vector_error_m=0.)
    for b in np.linspace(0, len(starts)-32, 8, dtype=int):
        s, n = starts[b:b+32], lengths[b:b+32]
        a = np.r_[0,n.cumsum()[:-1]]
        end = a+n-1
        ix = (np.arange(n.sum())+np.repeat(s-a,n)) % capacity
        data = {k:v[ix] for k,v in fields.items() if k in (
            'obs','action','reward','terminated','truncated','cost','condition','task_clock',
            'time_limit','event','native_event','m_i','r_goal','clean','collection_world_step')}
        td = TensorDict(data,batch_size=[len(ix)])
        y = {k:v.numpy() for k,v in data.items()}
        idx = np.flatnonzero(np.isin(np.arange(len(ix)), end, invert=True))
        j = idx+1
        result['observation_lives'] += len(a)
        result['observation_transitions'] += len(idx)
        o = y['obs'].astype(np.float64)
        mismatches(result, 'observation', (~np.isfinite(o).all(1)) | (o[:,6] != 0))
        mismatches(result, 'post_event', o[j,5] != (y['native_event'][j] != 0))
        term = y['terminated'][j] > 0
        goal = np.linalg.norm(o[j,:2]*200,axis=1)
        borderline = np.abs(goal-2.) <= 1e-4
        result['goal_borderline'] += int(borderline.sum())
        mismatches(result, 'post_goal', ((goal < 2.) != term) & ~borderline)
        expect_goal = y['m_i'][a] * y['terminated'][end] * y['clean'][end] * (o[a,5] == 0)
        mismatches(result, 'terminal_goal_component', ~np.isclose(y['r_goal'][end],expect_goal,atol=2e-5,rtol=0))

        # CLASSIC on the logged ego frame. Steering rotates the next goal vector.
        # At arrival the native simulator zeros velocity before recording the terminal observation.
        long, steer = y['action'][j].astype(np.float64).T
        speed = np.clip(o[idx,2]*100 + .4*long, -100, 100)
        beta = np.tanh(.5*np.tan(steer))
        yaw = .1*speed*np.cos(beta)*np.tan(steer)/(o[idx,4]*30)
        heading = np.sign(np.cos(beta-yaw))
        pred_v = np.where(term,0.,speed*heading)
        dv = np.abs(o[j,2]*100-pred_v)
        xy = 200*(o[idx,0] + 1j*o[idx,1])
        predicted = (xy - .1*speed*np.exp(1j*beta))*np.exp(-1j*yaw)
        dg = np.abs(predicted - 200*(o[j,0]+1j*o[j,1]))
        result['max_abs_speed_error_mps'] = max(result['max_abs_speed_error_mps'],float(dv.max()))
        result['max_goal_vector_error_m'] = max(result['max_goal_vector_error_m'],float(dg.max()))
        mismatches(result, 'action_speed', ~(dv <= 1e-4))
        mismatches(result, 'action_goal_vector', ~(dg <= 1e-3))

        # Use the same code paths as the original task queue and H=3 batch formatter.
        for lo, hi in zip(a,end):
            life = td[int(lo):int(hi)+1]
            inputs, act, cls, last, action_sum = _outcome(life)
            event = y['event'][lo+1:hi+1]
            hit = np.flatnonzero(event)
            size = int(hit[0])+1 if len(hit) else len(event)
            expected = (np.full(size,89+int(event[size-1])) if len(hit) else
                        np.arange(size-1,-1,-1) if y['terminated'][hi] else np.full(size,92))
            observations = torch.cat([life[k][:size] for k in ('obs','condition','task_clock')],dim=-1)
            mismatches(result,'task_queue', not (
                np.array_equal(cls.numpy(),expected) and torch.equal(inputs,observations)
                and torch.equal(act,life['action'][1:size+1])
                and last == int(y['collection_world_step'][hi])
                and action_sum == int(y['collection_world_step'][lo+1:lo+1+size].sum())))
        valid = n>H
        # One legal window per eligible sampled life, alternating its start and its end.
        left = np.where(np.arange(len(a))%2 == 0, a, end-H)[valid]
        if not len(left):
            continue
        window = td[torch.as_tensor(left[None,:]+np.arange(H+1)[:,None])]
        obs, actions, rewards, labels, _ = formatter._prepare_batch(window)
        expected_obs = torch.cat([window[k] for k in ('obs','condition','task_clock')],-1)
        expected_labels = torch.stack([
            window['terminated'][1:],window['truncated'][1:],window['cost'][1:],
            window['time_limit'][1:],window['r_goal'][1:],window['clean'][:-1],
            window['m_i'][:-1],window['native_event'][1:],window['clean'][1:]],-1)
        wrong = ((obs != expected_obs).any(-1).any(0)
                 | (actions != window['action'][1:]).any(-1).any(0)
                 | (rewards.squeeze(-1) != window['reward'][1:]).any(0)
                 | (labels != expected_labels).any(-1).any(0))
        result['packed_windows'] += len(left)
        mismatches(result, 'packed_window', wrong.numpy())


def inspect_group(g):
    path = ROOT/g/'checkpoints/resume-00300000.pt'
    ck = torch.load(path, weights_only=False, mmap=True, map_location='cpu')
    assert (ck['experiment'],ck['group'],ck['gradient_updates'],ck['total_world_steps']) == (
        'C_v12',g,STEP,STEP+WARM)
    r = ck['replay']
    cfg = ck['runtime']['native']
    assert (r['cost_kind'],cfg['dynamics_model'],cfg['action_type'],cfg['dt'],
            cfg['goal_radius'],cfg['goal_speed'],ck['spec']['horizon']) == (
                'frame','classic','continuous',.1,2.,100.,H)
    f = {k:v.numpy() for k,v in r['fields'].items()}
    capacity, total = int(r['capacity']),int(r['total_rows'])
    first_row = max(total-capacity,0)
    spans = np.asarray(r['spans'],dtype=np.int64)
    s,n = spans[spans[:,0]>=first_row].T
    assert np.all((n>=2)&(n<=91)) and np.array_equal(s[:-1]+n[:-1],s[1:]) and s[-1]+n[-1]==total
    first_uid = int(r['episodes'])-len(s)
    result = Counter()
    result.update(episodes_total=int(r['episodes']), committed_transitions=int(ck['replay_committed_transitions']),
                  capacity=capacity, partial_rows=int(s[0]-first_row), complete_lives=len(s),
                  complete_transitions=int((n-1).sum()), earliest_episode=first_uid,
                  latest_episode=int(r['episodes'])-1, short_lives=int((n<=H).sum()))
    mismatches(result,'supervision_counts', not (
        r['episodes']+ck['replay_committed_transitions']==total and
        r['outcome_counts']['formal']==r['mc']['completed']==r['mc']['vehicles']==
        r['outcome_counts']['vehicles'] and r['mc']['completed_actions']==r['mc']['actions']
        and not r['outcome_queue'] and not r['full_safety_queue'] and not r['pending']))
    logs, identity = episode_log(g,first_uid,int(r['episodes']),result)
    samples = []
    result.update(all_max_speed_diff=0.,all_max_goal_diff=0.)
    ids = np.arange(first_uid,int(r['episodes']))
    observed_q = np.empty(len(s),np.float32)
    result['earliest_world_step'] = int(f['collection_world_step'][s%capacity].min())
    result['last_world_step'] = int(logs[:,0].max())
    assert result['earliest_world_step'] >= WARM
    for b in range(0,len(s),256):
        sl = slice(b,b+256)
        start, length = s[sl],n[sl]
        life = np.repeat(np.arange(len(length)),length)
        pos = np.r_[0,length.cumsum()[:-1]]
        end = pos+length-1
        t = np.arange(length.sum())-pos[life]
        ix = (start[life]+t)%capacity
        row = {k:v[ix] for k,v in f.items() if k != 'obs' and v.ndim<=2 and (v.ndim==1 or v.shape[1]<=3)}
        log = logs[sl]
        action = t>0
        time = row['collection_world_step']
        ev, cost = row['native_event'], row['cost']
        term, trunc, limit = row['terminated'], row['truncated'], row['time_limit']
        goal = term==1
        done = goal | limit
        incident = ev!=0
        clean = row['clean']
        distance = row['initial_goal_distance']
        act = row['action']
        reward = row['reward']
        bonus = row['r_goal']
        amp = row['m_i']
        o=f['obs'][ix,:8].astype(float)
        initial = o[pos,5:8]
        typ0=identity.ego_type.to_numpy()[sl]
        mismatches(result,'formal_type_observation',np.rint(3*o[:,7])!=typ0[life])
        mismatches(result,'all_ego_input',~np.isfinite(o).all(1)|(o[:,6]!=0))
        j=np.flatnonzero(action)
        i=j-1
        mismatches(result,'all_post_event',o[j,5]!=incident[j])
        target_norm=np.linalg.norm(o[j,:2]*200,axis=1)
        borderline=abs(target_norm-2)<=1e-4
        result['all_borderline']+=int(borderline.sum())
        mismatches(result,'all_goal',((target_norm<2)!=goal[j])&~borderline)
        speed=np.clip(o[i,2]*100+.4*act[j,0].astype(float),-100,100)
        tang=np.tan(act[j,1].astype(float))
        beta=np.tanh(.5*tang)
        yaw=.1*speed*np.cos(beta)*tang/(30*o[i,4])
        projection=np.cos(beta-yaw)
        pred_v=np.where(goal[j],0.,speed*np.sign(projection))
        dv=np.abs(o[j,2]*100-pred_v)
        xy=200*(o[i,0]+1j*o[i,1])
        projected=(xy-.1*speed*np.exp(1j*beta))*np.exp(-1j*yaw)
        dg=np.abs(projected-200*(o[j,0]+1j*o[j,1]))
        result['all_max_speed_diff']=max(result['all_max_speed_diff'],float(dv.max()))
        result['all_max_goal_diff']=max(result['all_max_goal_diff'],float(dg.max()))
        mismatches(result,'all_action_speed',~(dv<=1e-4))
        mismatches(result,'all_action_target',~(dg<=1e-3))
        flip=(projection<0)&(abs(speed)>1e-4)&~goal[j]
        result['all_predicted_flips']+=int(flip.sum())
        observed=speed*o[j,2]<0
        result['all_observed_flips']+=int((observed&(abs(speed)>1e-4)).sum())
        result['all_observed_flips_confirmed']+=int((flip&observed).sum())
        for z in np.flatnonzero(flip|(dv>1e-4)|(dg>1e-3)):
            h=j[z]
            samples.append(dict(group=g,replay_episode=ids[sl][life[h]],tick=t[h]-1,
                kind='flip' if flip[z] else 'motion',v_nominal=speed[z],v_observed=o[h,2]*100,
                action_steer=act[h,1],length=30*o[h-1,4],dv=dv[z],dg=dg[z],
                **identity.iloc[b+life[h]].to_dict()))
        typ = np.rint(initial[:,2]*3).astype(int)
        has_initial = initial[:,0]>0
        clean_goal = (clean[end] > 0)&goal[end]&(amp[end]>0)
        result['pedestrians'] += int((typ==2).sum())
        result['cyclists'] += int((typ==3).sum())
        result['initial_incident'] += int(has_initial.sum())
        result['masked_clean_goal'] += int((has_initial & clean_goal & (bonus[end]==0)).sum())
        for h in np.flatnonzero(has_initial & clean_goal):
            samples.append(dict(group=g,replay_episode=ids[sl][h],tick=length[h]-2,kind='initial',
                   expected_if_clean=amp[end[h]],actual_bonus=bonus[end[h]],**identity.iloc[b+h].to_dict()))
        mismatches(result,'initial_type',~np.isin(typ,[1,2,3]))
        mismatches(result,'terminal_bonus_full',~np.isclose(bonus[end],
             np.where(clean_goal & ~has_initial, amp[end], 0.),atol=2e-5,rtol=0))
        # Binary frame labels include repeated collisions. Task supervision ends at first event.
        cumulative = np.cumsum(incident)
        prior = cumulative[pos]-incident[pos]
        expected_clean = cumulative==prior[life]
        mismatch_start = (~np.isnan(act[pos]).all(1) | ~np.isnan(term[pos]) |
                          ~np.isnan(reward[pos]) | ~np.isnan(cost[pos]) |
                          trunc[pos] | limit[pos] | incident[pos] | (bonus[pos]!=0))
        mismatches(result,'initial_placeholders',mismatch_start)
        mismatches(result,'life_id', (row['episode'] != ids[sl][life]) | (row['map_id'] != log[life,1]))
        mismatches(result,'timestamp', (time != log[life,0]-STRIDE*(length[life]-1-t)) |
                   (time%STRIDE!=0) | (time>STEP+WARM))
        mismatches(result,'condition', (row['condition'] != log[life,13:]).any(1) |
                   ~np.isfinite(row['condition']).all(1))
        tau,base = row['task_clock'].T
        mismatches(result,'clock',~np.isclose(tau,1.-t/90,atol=1e-6,rtol=0) |
                   (base != log[life,11]) | (base < 1/3-1e-6) | (base>1.))
        mismatches(result,'finite_action_reward',action & (~np.isfinite(act).all(1) |
                   (np.abs(act)>1).any(1) | ~np.isfinite(reward-bonus)))
        mismatches(result,'event',~np.isin(ev,[0,1,2]) | (ev!=row['event']))
        mismatches(result,'frame_cost',action & (cost!=incident))
        mismatches(result,'clean',clean!=expected_clean)
        mismatches(result,'clean_goal',row['clean_goal']!=expected_clean[end][life])
        mismatches(result,'termination', ((goal|trunc)!=(t==length[life]-1)) |
                   (done!=(t==length[life]-1)) | (limit!=(t==90)) |
                   (action & ~np.isin(term,[0,1])))
        mismatches(result,'goal_amplitude', (distance!=distance[pos][life]) |
                   ~np.isclose(amp,1.5*np.clip((distance-2.)/8.,0,1),atol=2e-6,rtol=0))
        mismatches(result,'goal_position', (bonus!=0) & (~goal | ~expected_clean |
                   ~np.isclose(bonus,amp,atol=2e-5,rtol=0)))
        result['incident_frames'] += int(incident.sum())
        result['same_tick_incident_goal'] += int((goal&incident).sum())
        result['reached_at_limit'] += int((goal&limit).sum())
        result['safety_action_labels'] += int(action.sum())
        result['task_action_labels'] += int((expected_clean & ~done).sum())
        result['first_incident_actions'] += int((~expected_clean[end]).sum())
        result['safe_arrivals'] += int((expected_clean[end]&goal[end]).sum())
        result['clean_timeouts'] += int((expected_clean[end]&~goal[end]).sum())
        result['post_incident_actions'] += int((~expected_clean & ~done).sum())
        for j, count in enumerate(np.bincount(2*incident[action].astype(int)+goal[action],minlength=4)):
            result['joint_class_'+str(j)] += int(count)
        sums = lambda val: np.add.reduceat(val.astype(np.float64),pos)
        mismatches(result,'episode_log', (length-1!=log[:,2]) | (term[end]!=log[:,3]) |
                   (trunc[end]!=log[:,4]) | (limit[end]!=log[:,5]) | (goal[end]!=log[:,6]) |
                   (sums(ev==1)!=log[:,7]) | (sums(ev==2)!=log[:,8]) |
                   (sums(incident)!=log[:,9]) | (sums(bonus)!=log[:,12]) |
                   ~np.isclose(sums(np.where(action,reward,0.)),log[:,10],atol=2e-5,rtol=1e-6))
        observed_q[sl] = sums(incident*GAMMA**np.maximum(t-1,0))
    pd.DataFrame(samples or [dict(group=g,kind='none')]).to_csv(OUT/f'replay_examples_{g}.csv',index=False)
    feedback_log(g,logs[:,0],observed_q,result)
    observation_sample(r['fields'],s,n,capacity,result)
    errors = sum(v for k,v in result.items() if k.startswith('bad_'))
    return dict(group=g, errors=errors, **result)


def publish(records):
    df = pd.DataFrame(records)
    df.to_csv(OUT/'replay_check.csv',index=False)
    lines = [
        '# 正式 Replay 的采集与标签对齐',
        '',
        '从每辆完整首生初帧读取事故位和对象类型，逐车检查终点奖励是否符合含初始事故的 DDR 口径。只读各组 300K 的 `checkpoints/resume-00300000.pt`、`logs/episodes.jsonl` 和 `logs/feedback.jsonl`。'
        '按绝对行号和环形容量恢复仍完整的首生轨迹，以 replay_episode 对齐采集日志。'
        '略去已覆盖的轨迹及最老的不完整片段，不剔除短于 3 步的完整首生。',
        '',
        '| 模型 | 完整首生 / 累计提交 | 检查转移 / 累计提交 | 最早采集世界步 | 残片行 | 反馈批 | 失败项次 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for r in records:
        lines.append('| {group} | {complete_lives:,} / {episodes_total:,} | {complete_transitions:,} / {committed_transitions:,} | {earliest_world_step:,} | {partial_rows} | {feedback_batches:,} | {errors} |'.format(**r))
    lines += ['', '## 时间、动作和监督', '',
        '采集器按首生分车提交。第 j 行提供决策观测、偏好和时钟，第 j+1 行提供两维动作、奖励、原生事件、成本、到达和截断。'
        '初行的动作、奖励、成本、到达均为空值。相邻行间隔 16 个训练世界步，对应同场 0.1 秒。逐行核对同车、地图、偏好、采集时刻、剩余时钟、动作范围、初距与目标幅度，逐车核对末时刻、步数、到达、截断、时限、碰撞与出界帧、总成本、奖励和目标分量。'
        '终止可以和场景截断同帧。到达或第 90 步到期才结束首生。',
        '',
        '成本按碰撞或出界帧逐帧计 1。clean 包含本行已发生的事件，clean_goal 表示整段无事故，含无事故超时。'
        '任务监督保留首事故动作，碰撞和出界类为 90、91，无事故到达按剩余动作倒计数，无事故超时为 92。'
        '安全监督覆盖事故后直到首生结束的动作。逐车重算按 0.997 折扣的初始事故帧回报，与实际反馈日志每批新增车辆数、事故率和平均回报比对，跳过可能不全的最早一批。'
        '当步联合标签为 2 × 事故指示 + 到达指示，事故与到达可同时出现。',
        '', '| 模型 | 任务动作 | 安全动作 | 事故后动作 | 事故帧 | 当步联合标签 0 / 1 / 2 / 3 |',
        '|---|---:|---:|---:|---:|---:|']
    for r in records:
        lines.append('| {group} | {task_action_labels:,} | {safety_action_labels:,} | {post_incident_actions:,} | {incident_frames:,} | {joint_class_0:,} / {joint_class_1:,} / {joint_class_2:,} / {joint_class_3:,} |'.format(**r))
    lines += ['', '## 逐行自车状态与抽样核对完整观测、实际打包', '',
        '按全部提交日志的地图和受控槽对照训练名单与 track_id。采集器使用 scene_life == 1 筛选首生，日志 life_id 为每个环境槽的累计生命编号，核对非负、严格递增，允许因未提交的生命跳号。对留存的全部完整轨迹核对前八个自车特征。沿 FIFO 等距取 8 个连续块，每块 32 辆首生，另对这些块读取完整观测。用原始前帧自车速度、车长、目标向量及后行纵向和转向动作，按 CLASSIC 单步公式预推后帧有符号速度和旋转后的目标向量。到达帧按原生时序将速度清零。'
        '容差为 0.0001 m/s 和 0.001 m。核对观测事故位与同帧事件、目标距离与终止，距离到达半径边界不足 0.0001 m 的判定单列。'
        '对实际采集行调用正式任务标签函数和批次格式化函数，并独立重算任务目标。每条够长的抽样轨迹取一个 3 步窗口，交替使用首尾窗口，比对观测、动作、奖励和 9 列标签。',
        '', '| 模型 | 抽样首生 | 转移 | 3 步窗口 | 速度最大误差 m/s | 目标向量最大误差 m | 半径边界 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for r in records:
        lines.append('| {group} | {observation_lives:,} | {observation_transitions:,} | {packed_windows:,} | {max_abs_speed_error_mps:.3g} | {max_goal_vector_error_m:.3g} | {goal_borderline} |'.format(**r))
    lines += ['', '## 覆盖边界', '']
    lines += [f'全量 {df.complete_transitions.sum():,} 个转移的速度与目标向量最大绝对误差分别为 {df.all_max_speed_diff.max():.5g} m/s 和 {df.all_max_goal_diff.max():.5g} m。'
              f'到达半径边界 {df.all_borderline.sum()} 帧。非到达、推进速率绝对值大于 0.0001 m/s 的记录中，按新朝向投影预测反号 {df.all_predicted_flips.sum():,} 帧，观测反号 {df.all_observed_flips.sum():,} 帧，其中两者一致反号 {df.all_observed_flips_confirmed.sum():,} 帧。', '']
    if df.errors.sum():
        for r in records:
            issues = [f'{k} = {v}' for k,v in r.items() if k.startswith('bad_') and v]
            if issues:
                lines.append(f"- {r['group']} 的不一致项包括 " + '、'.join(issues)+'。')
    else:
        lines.append('上述检查未发现不一致。')
    lines += ['', '按字段累计失败项次，同一行可能触发多项。检查使用冻结的正式数据，未执行训练或重放更新。'
        '任务和安全队列在此断点已消费，逐行动作标签依据留存记录复原，历史随机采样的每个批次无法复原。'
        '正式 Replay 未保存每个邻车槽的实体身份及完整场景轨迹。仅凭槽内零速无法区分静态和回放实体，也无法核实历史每个邻车的差分速度。'
        '本项结果限于采集与标签关系，不能证明正式训练曾使用修正观测。', '',
        '[逐模型检查与各类不一致计数](replay_check.csv)']
    (OUT/'REPLAY.md').write_text('\n'.join(lines)+'\n')


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.getpriority(os.PRIO_PROCESS,0) >= 15
    assert torch.get_num_threads() == 2 and torch.get_num_interop_threads() == 1
    assert OUT == Path(__file__).resolve().parent
    records = []
    while True:
        todo = [g for g in groups() if g not in {r['group'] for r in records}]
        if not todo:
            break
        memo=OUT/('replay_'+todo[0]+'.json')
        if '--replay' not in os.sys.argv and memo.is_file() and 'bad_life_counter' in json.loads(memo.read_text()) and memo.stat().st_mtime>Path(__file__).stat().st_mtime:
            row=json.loads(memo.read_text())
        else:
            row = inspect_group(todo[0])
            memo.with_suffix('.part').write_text(json.dumps(row,indent=2))
            memo.with_suffix('.part').replace(memo)
        print('Replay',row['group'],row['complete_transitions'], 'errors',row['errors'], flush=True)
        records.append(row)
    publish(records)


if __name__=='__main__':
    main()

