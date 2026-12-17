"""CPU-only paired policy diagnostics on one immutable set of pre-action observations.

Run ./cpu.sh common_states.py after evaluations. No trainer, optimizer, queue or
native simulator is imported. Cached results require a completed fixed evaluation
and the exact, immutable step checkpoint on every invocation.
"""
from pathlib import Path
import gc
import json
import os
import sys
from time import perf_counter

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / 'C_v12'
CACHE = ROOT / 'build' / 'common_states'
sys.path[:0] = [str(OLD/'analysis/cpu_diagnostics'), str(ROOT.parents[3]/'tdmpc2'), str(ROOT.parent)]
import network
from inputs import complete_indices
from tail import _path as legacy_path

SEED, THRESHOLD = 1213, 1e-7
STEPS = (100000, 200000, 300000)
POLICIES = ('stochastic', 'deterministic', 'deployment')
SCOPES = ('sample', 'pre1_5')
AXES = ('accel', 'steer')
PATHS = ('full', 'stop')
VERSIONS = ('C_v12', 'C_v13')
BRANCHES = ('D', 'B')
MODES = dict(stochastic='随机代理', deterministic='原偏好均值', deployment='默认部署动作')
METRICS = ('sat_rate', 'weak_rate', 'lost_rate', 'inward_rate', 'inward_lost_rate',
           'outward_lost_rate', 'inward_lost_share', 'norm_ratio')
FORMAT = 'v1'


def save_csv(df, path):
    tmp = path.with_suffix('.csv.tmp')
    df.to_csv(tmp, index=False, float_format='%.12g', na_rep='NA')
    tmp.replace(path)


def save_npz(path, **arrays):
    tmp = path.with_suffix('.npz.tmp')
    with tmp.open('wb') as f:
        np.savez(f, **arrays)
    tmp.replace(path)


def committed(version, group, step):
    base = (OLD if version == 'C_v12' else ROOT) / group
    eval_dir = base/'evaluations'/str(step)
    path = base/'checkpoints'/f'step-{step:08d}.pt'
    marker = eval_dir/'default_actor.json'
    if not (marker.is_file() and path.is_file() and
            all((eval_dir/f'default_actor_{name}.csv').is_file() for name in ('all_vehicles', 'targets'))):
        return None
    record = json.loads(marker.read_text())
    identity = (version, group, step, step, 'fixed', int(group[1]))
    assert tuple(record[k] for k in ('experiment','group','step','checkpoint_updates','cohort','training_seed')) == identity
    if 'readout' not in record or not (eval_dir/'readout_frames.npz').is_file():
        return None
    return path


def make_pool():
    """Only the immutable D1 snapshot is consulted for the *inputs* of every row."""
    path = OLD/'D1/checkpoints/resume-00300000.pt'
    saved = torch.load(path, mmap=True, map_location='cpu', weights_only=False)
    assert (saved['experiment'], saved['group'], saved['gradient_updates']) == ('C_v12','D1',300000)
    r = saved['replay']
    fields = {k:v.numpy() for k,v in r['fields'].items()}
    capacity = r['capacity']
    spans = np.asarray(r['spans'], dtype=np.int64)
    spans = spans[spans[:,0] >= r['total_rows'] - capacity]
    assert (spans.sum(1) <= r['total_rows']).all() and (spans[:,1] >= 2).all()
    origins = fields['map_id'][spans[:,0] % capacity]
    rng = np.random.default_rng(SEED)
    all_maps = np.unique(origins)
    sampled = np.sort(rng.choice(all_maps, min(256,len(all_maps)), replace=False))
    start, length = spans[np.isin(origins, sampled)].T
    n = length-1
    tick = np.arange(n.sum()) - np.repeat(n.cumsum()-n, n)
    abs_row = np.repeat(start,n) + tick
    ix, nxt = abs_row % capacity, (abs_row+1) % capacity
    episode, maps = fields['episode'][ix], fields['map_id'][ix]
    assert np.array_equal(episode, fields['episode'][nxt])
    assert len(np.unique(episode)) == len(n)
    assert (fields['collection_world_step'][nxt]-fields['collection_world_step'][ix] == 16).all()
    assert np.isfinite(fields['terminated'][nxt]).all()
    v, _, first, typ, clean = complete_indices(tick, fields['native_event'][nxt],
        fields['terminated'][nxt].astype(bool), fields['time_limit'][nxt].astype(bool), [episode, maps])
    assert np.array_equal(clean, fields['clean'][ix].astype(bool))
    tau = fields['task_clock'][ix,0]
    assert np.allclose(tau, 1-tick/90., atol=1e-6)
    eligible = clean & (tau > .5/90)
    sample = np.zeros(len(ix), dtype=bool)
    sample[rng.choice(np.flatnonzero(eligible), min(8192, int(eligible.sum())), replace=False)] = True
    # The auxiliary window must never change the primary sample or its denominator.
    ahead = first[v]-tick
    pre = eligible & (ahead >= 1) & (ahead <= 5)
    sel = np.flatnonzero(sample | pre)
    sel = sel[np.argsort(ix[sel])]
    x = np.concatenate([fields[key][ix[sel]] for key in ('obs','condition','task_clock')],1)
    assert x.shape == (len(sel),1126) and np.isfinite(x).all()
    labels = dict(map_id=maps[sel], episode=episode[sel], absolute_index=abs_row[sel], tick=tick[sel],
                  sample=sample[sel], pre1_5=pre[sel], incident_kind=typ[v[sel]],
                  until_incident=np.where(typ[v[sel]]>0, ahead[sel], -1))
    metadata = dict(available_maps=len(all_maps), maps=len(sampled), vehicles=len(start),
                    candidate_actions=len(ix), after_incident=int((~clean).sum()),
                    expired=int((clean & ~eligible).sum()), eligible=int(eligible.sum()),
                    source=str(path), seed=SEED, cache_format=FORMAT)
    return dict(**labels, obs=x, maps=sampled, metadata=np.array(json.dumps(metadata)))


def pool():
    # Re-read only the selected observations by CPU mmap. Do not persist features.
    d = make_pool()
    gc.collect()
    d['metadata'] = json.loads(str(d['metadata']))
    assert d['metadata']['cache_format'] == FORMAT
    assert (d['obs'][:, -2] > .5/90).all()
    ids = pd.DataFrame({k:x for k,x in d.items() if k not in ('obs','maps','metadata')})
    assert not ids.duplicated(['map_id','episode','tick']).any()
    ids.insert(0,'sample_id',np.arange(len(ids)))
    id_path = ROOT/'common_ids.csv'
    if id_path.exists():
        prior = pd.read_csv(id_path)
        assert ids.equals(prior.astype(ids.dtypes.to_dict())), 'source replay IDs changed'
    else:
        save_csv(ids, id_path)
    d['obs'] = torch.from_numpy(d['obs'])
    d['cluster'] = np.searchsorted(d['maps'], d['map_id'])
    d['eps'] = torch.randn((len(ids),4,2), generator=torch.Generator(device='cpu').manual_seed(SEED))
    return d


def pre_action(model, z, eps):
    mu, raw = model._pi(z).chunk(2, -1)
    std = network.math.log_std(raw, model.log_std_min, model.log_std_dif).exp()
    return mu + eps*std, mu, std


def gradients(ag, read, z, tape, check=False):
    """J_P uses the joint event readout and first-incident probability tail.

    Differentiate only w.r.t. the root action and its unsquashed argument. At
    this root, detaching all later predictions gives the stopped-state derivative
    while preserving the root event's derivative in every subsequent weight.
    Validate both derivatives against the literal stop/full rollout.
    """
    assert ag.before_deadline(z).all()
    u, mu, sigma = pre_action(ag.model, z, tape[:,0])
    u = u.detach().requires_grad_()
    a0 = a = u.tanh()
    w = ws = torch.ones_like(z[:,:1])
    jp = js = torch.zeros_like(w)
    root = z
    for h in range(3):
        _, e = read(z, a)
        pn, _, pc, pb = e.split(1,-1)
        jp = jp + w*(pc+pb)
        js = js + ws*((pc+pb).detach() if h else pc+pb)
        z = ag.model.next(z, a, None)
        alive = ag.before_deadline(z)
        w = w * pn * alive
        ws = ws * (pn.detach() if h else pn) * alive
        z = torch.where(alive, z, 0.)
        a = pre_action(ag.model, z, tape[:,h+1])[0].tanh()
    p = network.safety_members(ag, z, a, detach=True)[0].mean(0)
    jp, js = jp+w*p, js+ws*p.detach()
    assert torch.equal(jp, js)
    result = dict(u=u.detach(), mu=mu, sigma=sigma, a=a0.detach(), risk=jp.detach())
    for name, value in zip(PATHS, (jp, js)):
        ga, gu = torch.autograd.grad(value.sum(), (a0,u), retain_graph=(name=='full'))
        torch.testing.assert_close(gu, (1-a0.detach().square())*ga, rtol=1e-4, atol=1e-6)
        result[name+'_ga'] = ga
        result[name+'_gu'] = gu
        if check:
            test = u.detach().requires_grad_()
            act = test.tanh()
            valid = torch.ones_like(value, dtype=torch.bool)
            other = legacy_path(ag, read, root, act, list(tape[:,1:].unbind(1)), valid, valid,
                                name=='full', reward=False)[2]
            torch.testing.assert_close(value.detach(), other.detach(), rtol=0, atol=1e-7)
            ref = torch.autograd.grad(other.sum(), (act, test))
            torch.testing.assert_close((ga,gu), ref, rtol=1e-4, atol=1e-6)
    assert all(torch.isfinite(x).all() for x in result.values())
    return {k:x.numpy() for k,x in result.items()}


def probe(ag, read, d):
    from collections import defaultdict
    chunks = {p:defaultdict(list) for p in POLICIES}
    for i in range(0, len(d['obs']), 512):
        obs = d['obs'][i:i+512]
        eps = d['eps'][i:i+512]
        with torch.no_grad():
            original = ag.model.encode(obs,None)
            default = obs.clone()
            default[:,-5:-2] = 1.
            deployed = ag.model.encode(default,None)
        for policy in POLICIES:
            z = deployed if policy=='deployment' else original
            tape = eps if policy=='stochastic' else torch.zeros_like(eps)
            values = gradients(ag, read, z, tape, check=i==0)
            if policy != 'stochastic':
                assert np.allclose(values['a'], network.actor(ag,z).numpy(), rtol=0, atol=1e-7)
            for k,x in values.items():
                chunks[policy][k].append(x)
    return {p:{k:np.concatenate(x) for k,x in t.items()} for p,t in chunks.items()}


def div(x,y):
    return np.divide(x,y,out=np.full(np.broadcast_shapes(np.shape(x),np.shape(y)),np.nan),where=np.asarray(y)>0)


def metrics(t):
    n, sat, weak, good, lost, inward, inlost, outward, outlost, ga2, gu2 = t.T
    return dict(sat_rate=div(sat,n), weak_rate=div(weak,n), lost_rate=div(lost,good),
                inward_rate=div(inward,inward+outward), inward_lost_rate=div(inlost,inward),
                outward_lost_rate=div(outlost,outward), inward_lost_share=div(inlost,n),
                norm_ratio=np.sqrt(div(gu2,np.where(ga2>THRESHOLD**2,ga2,0))))


def row(d, batch, meta, scope, policy, path, axis):
    selected = d[scope]
    j = AXES.index(axis)
    def col(k):
        return batch[k][selected,j]
    a, u, mu, sigma, ga, gu = [col(k) for k in ('a','u','mu','sigma',path+'_ga',path+'_gu')]
    sat = np.abs(a) >= .99
    good = np.abs(ga) > THRESHOLD
    weak_u = np.abs(gu) <= THRESHOLD
    lost = good & weak_u
    # Risk reduction points along d = -dJ_P/da on each normalized axis.
    inward = sat & good & (a*(-ga)<0)
    outward = sat & good & (a*(-ga)>0)
    assert np.array_equal(inward | outward, sat & good)
    stat = dict(n=np.ones(len(a)), saturated=sat, weak_a=~good, usable=good, lost=lost,
                inward=inward, inward_lost=inward & lost, outward=outward, outward_lost=outward & lost,
                ga2=ga.astype(float)**2, gu2=gu.astype(float)**2)
    cluster = d['cluster'][selected]
    terms = np.stack([np.bincount(cluster, weights=x, minlength=len(d['maps'])) for x in stat.values()],1)
    res = dict(**meta, scope=scope, policy=policy, path=path, actual=path==meta['risk_path'], axis=axis,
               maps=np.unique(cluster).size, lives=np.unique(d['episode'][selected]).size,
               sat_pos=int((a>=.99).sum()), sat_neg=int((a<=-.99).sum()), sat_weak=int((sat&~good).sum()),
               inward_pos=int((inward&(a>0)).sum()), inward_neg=int((inward&(a<0)).sum()))
    res.update(zip(stat, terms.sum(0)))
    res.update({k:float(v) for k,v in metrics(terms.sum(0)).items()})
    if len(a):
        jac = 1.-a*a
        res.update(risk=batch['risk'][selected,0].mean(), max_chain_error=abs(gu-jac*ga).max(),
                   mu_mean=mu.mean(), sigma_mean=sigma.mean(), ga_mean=ga.mean(), gu_mean=gu.mean(),
                   weighted_gu_l2=np.sqrt(res['gu2'])*meta['risk_weight'] if res['actual'] else np.nan)
        for name, val in [('abs_ga',abs(ga)),('abs_gu',abs(gu)),('jac',jac),('abs_u',abs(u)),
                          ('abs_mu',abs(mu)), ('sigma',sigma), ('inward_abs_ga',abs(ga[inward])),
                          ('inward_abs_gu',abs(gu[inward]))]:
            if len(val):
                for q, quant in zip((10,50,90),np.quantile(val,[.1,.5,.9])):
                    res[f'{name}_q{q}'] = quant
    return res, terms


def evaluate(key, ckpt, d):
    version, model, step = key
    saved = torch.load(ckpt, mmap=True, weights_only=False, map_location='cpu')
    assert (saved['experiment'], saved['group'], saved['gradient_updates'], saved['spec']['seed']) == (
        version, model, step, int(model[1]))
    spec = saved['spec']
    assert spec['imagine_h']==3 and spec['reward_bptt'] and spec['risk_bptt']==(model[0]=='D')
    ag, read = network.build(saved)
    assert read is not None and not any(x.requires_grad for x in ag.model.parameters())
    assert not any(x.requires_grad for x in read.parameters())
    lam = float(saved['pid_readings']['lambda_eff'])
    bp = float(saved['calibration']['b_P'])
    if step==100000:
        assert lam==0.
    meta = dict(experiment=version, model=model, method=model[0], seed=int(model[1]), step=step,
                risk_path='full' if spec['risk_bptt'] else 'stop', lambda_eff=lam, b_P=bp,
                risk_weight=lam/(1+lam)/bp)
    outputs = probe(ag, read, d)
    records, all_terms = [], []
    for scope in SCOPES:
        for policy in POLICIES:
            for path in PATHS:
                for axis in AXES:
                    rec, terms = row(d, outputs[policy], meta, scope, policy, path, axis)
                    records.append(rec)
                    all_terms.append(terms)
    return pd.DataFrame(records), np.stack(all_terms)


CONTRASTS = {
    '13D-12D': {'13D':1, '12D':-1},
    '13B-12B': {'13B':1, '12B':-1},
    '13D-13B': {'13D':1, '13B':-1},
    '12D-12B': {'12D':1, '12B':-1},
    'interaction': {'13D':1, '13B':-1, '12D':-1, '12B':1},
}


def paired(nodes, n_maps):
    """Map-cluster bootstrap, common draws across all methods, updates, seeds and subsets."""
    weights = np.empty((20001,n_maps))
    weights[0] = 1.
    weights[1:] = np.random.default_rng(SEED).multinomial(n_maps, np.full(n_maps,1./n_maps), size=20000)
    out = []
    for seed in (1,2,3):
        for step in STEPS:
            available = {v[-2:]+g[0]: node for (v,g,k),node in nodes.items() if g[1]==str(seed) and k==step}
            for scope in SCOPES:
                for policy in POLICIES:
                    for axis in AXES:
                        values = {}
                        for group,(df, terms) in available.items():
                            pick = np.flatnonzero(df.actual & (df.scope==scope) & (df.policy==policy) & (df.axis==axis))
                            assert len(pick)==1
                            values[group] = metrics(weights @ terms[pick[0]])
                        for name,coef in CONTRASTS.items():
                            missing = ','.join(k for k in coef if k not in values)
                            for metric in METRICS:
                                record = dict(seed=seed, step=step, contrast=name, scope=scope, policy=policy,
                                              axis=axis, metric=metric, unavailable=missing or 'none',
                                              delta=np.nan, low=np.nan, high=np.nan, valid_draws=0)
                                if not missing:
                                    diff = sum(v*values[g][metric] for g,v in coef.items())
                                    keep = diff[1:][np.isfinite(diff[1:])]
                                    low,high = np.quantile(keep,[.025,.975]) if len(keep) else (np.nan,np.nan)
                                    record.update(delta=diff[0], low=low, high=high, valid_draws=len(keep))
                                out.append(record)
    return pd.DataFrame(out)


def figure(main):
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    font = FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    plt.rcParams.update({'font.family':font.get_name(),'axes.unicode_minus':False})
    rows = [(mode,g+str(s)) for mode in ('stochastic','deployment') for s in (1,2,3) for g in BRANCHES]
    cols = [(version,k) for version in VERSIONS for k in STEPS]
    df = main.set_index(['policy','model','experiment','step'])
    fig, axes = plt.subplots(1,2, figsize=(10.6,6.1), constrained_layout=True)
    for ax, metric, title in zip(axes, ('sat_rate','inward_lost_rate'), ('纵向饱和率','纵向向内转弱率')):
        vals = np.array([[df.at[r+c,metric] if r+c in df.index else np.nan for c in cols] for r in rows])
        ax.imshow(np.ma.masked_invalid(vals),vmin=0,vmax=1,cmap='Blues',aspect='auto')
        ax.set_facecolor('#eff1f4')
        for i,row in enumerate(vals):
            for j,x in enumerate(row):
                ax.text(j, i, f'{x:.1%}' if np.isfinite(x) else 'NA',
                        color='white' if x>.58 else '#173244' if np.isfinite(x) else '#818d97',
                        ha='center', va='center', fontsize=9)
        ax.set_xticks(range(len(cols)), [v[-2:]+'\n'+str(k//1000)+'K' for v,k in cols])
        ax.set_yticks(range(len(rows)), [f'{MODES[mode]}  {g}' for mode,g in rows] if ax is axes[0] else ['']*len(rows))
        ax.set_title(title, fontsize=13)
        ax.axvline(2.5, color='white', lw=2.6)
        ax.axhline(5.5, color='white', lw=2.6)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
    fig.suptitle('同一组训练地图状态  |  首动作风险导数 · 12 与 13 分别为实验版本',fontsize=14)
    tmp = ROOT/'figures/common_states.tmp'
    fig.savefig(tmp, dpi=170, format='png')
    plt.close(fig)
    tmp.replace(ROOT/'figures/common_states.png')


def fraction(a,b):
    return f'{int(a):,}/{int(b):,} ({a/b:.1%})' if b else 'NA'


def report(d, stats, pair):
    valid = stats[stats.actual]
    main = valid[(valid.scope=='sample') & (valid.axis=='accel')]
    old = main[main.experiment=='C_v12']
    new = main[main.experiment=='C_v13']
    m = d['metadata']
    lines = ['# 共同状态上的动作饱和与风险导数','',
        f'已复核 C_v12 的 {len(old)//3}/18 个节点和 C_v13 的 {len(new)//3}/18 个节点。仅统计通过固定集评估完成标记检查的 100K、200K、300K 精确权重。']
    if not len(new):
        lines += ['', '**目前只有旧熵基线。** C_v13 尚无可复核节点。新旧差及交互均为 NA。']
    lines += ['', '## 样本与分母','',
        f'从 C_v12 D1 300K 不可变续训存档的完整、未覆写首生中，以 1213 为种子从 {m["available_maps"]:,} 张地图等概率抽取 {m["maps"]:,} 张。'
        f'共 {m["vehicles"]:,} 条首生、{m["candidate_actions"]:,} 个动作，排除事故后的 {m["after_incident"]:,} 帧及时间耗尽的 {m["expired"]:,} 帧。'
        f'在剩余 {m["eligible"]:,} 个有效起点中均匀无放回抽取 {int(d["sample"].sum()):,} 帧，覆盖 {len(np.unique(d["map_id"][d["sample"]])):,} 张图、{len(np.unique(d["episode"][d["sample"]])):,} 辆首生车。'
        f'另列这些地图内旧轨迹首次事故前 1 至 5 步的全部 {int(d["pre1_5"].sum()):,} 帧。辅助窗口可以与主样本重叠，分别统计。',
        '', '每步 0.1 秒，状态取 j，参考事故和终止标记取 j+1。保留首次事故对应动作。每个模型重编码相同原始观测。这里只比较各自策略在共同状态的首动作及模型内三步风险，不把参考轨迹的事故当作新动作的结果。', '',
        '随机代理保留原偏好，起点和三个后续动作按训练时的重参数化规则采样。各模型、种子和节点共用同一份四步标准正态扰动。原偏好均值组仅将扰动清零，默认部署动作组还把三个偏好设为 1，均按 tanh(μ) 闭环展开。后两组的差异包含偏好变化。三组都在旧训练分布取状态，无法代表新策略的自然访问分布。', '',
        '风险为未缩放的首次事故概率 J_P，三步联合事件读出接安全头五成员概率均值。B 截断后继隐状态梯度，D 保留。两种路径都计算，正文按各自训练路径展示。阈值用逐样本导数，未乘 λ、未除以安全尺度或批大小。100K 的实际安全乘子为零。', '',
        '逐轴令 gₐ = ∂J_P/∂a，d = −gₐ，gᵤ = (1−a²)gₐ。绝对导数 ≤ 10⁻⁷ 记作弱，饱和定义为 |a| ≥ 0.99。先剔除原弱导数，再在饱和项中按 a·d < 0 判向内，a·d > 0 判向外。向内转弱率的分母只含饱和、原有效且向内的分量，分子是其中压缩后转弱的分量。各策略的分母会变化，因此另报向内转弱占全部状态的比例。', '',
        '![共同状态上的纵向动作](figures/common_states.png)', '',
        '## 纵向首动作','',
        '原弱和饱和的分母均为全部有效起点。最后两列为导数绝对值中位数和同批样本的 ‖gᵤ‖₂/‖gₐ‖₂。分母为零记 NA。', '',
        '| 版本 | 组 | 节点 | 动作 | 饱和 | 原弱 | 向内转弱 | 向外转弱 | gₐ / gᵤ | 范数比 |',
        '|---|---|---:|---|---:|---:|---:|---:|---:|---:|']
    for r in main.sort_values(['model','step','policy','experiment']).itertuples():
        if r.policy=='deterministic':
            continue
        lines.append(f'| {r.experiment[-2:]} | {r.model} | {r.step//1000}K | {MODES[r.policy]} | '
                     f'{fraction(r.saturated,r.n)} | {fraction(r.weak_a,r.n)} | {fraction(r.inward_lost,r.inward)} | '
                     f'{fraction(r.outward_lost,r.outward)} | {r.abs_ga_q50:.3g} / {r.abs_gu_q50:.3g} | {r.norm_ratio:.3g} |')
    lines += ['', '## 配对差值','',
        '下表按训练种子分列。每次在同一组地图上整体有放回重抽，保留图内全部选中状态及模型配对，重新计算各自分母。区间为 20,000 次配对重采样的 95% 百分位区间，单位为百分点，仅反映这批地图的波动。交互为 (13D−13B)−(12D−12B)。', '',
        '| 种子 | 节点 | 比较 | 动作 | 饱和率差 | 向内转弱率差 | 向内转弱占比差 |',
        '|---:|---:|---|---|---:|---:|---:|']
    sub = pair[(pair.axis=='accel') & (pair.scope=='sample') & (pair.policy!='deterministic')]
    def interval(row):
        return (f'{100*row.delta:+.2f} [{100*row.low:+.2f}, {100*row.high:+.2f}]'
                if np.isfinite(row.delta) and row.valid_draws else 'NA')
    for (seed,step,name,policy),part in sub.groupby(['seed','step','contrast','policy']):
        if part.unavailable.iloc[0] != 'none' or (step!=300000 and name not in ('13B-12B','13D-12D')):
            continue
        by = part.set_index('metric')
        vals = ' | '.join(interval(by.loc[metric]) for metric in ('sat_rate','inward_lost_rate','inward_lost_share'))
        lines.append(f'| {seed} | {step//1000}K | {name} | {MODES[policy]} | {vals} |')
    lines += ['', '缺少对应节点时不替换种子或时点，完整缺项见配对表。希望向内只表示模型给出的局部风险下降方向。转弱率降低不能直接推出安全更新增大或事故减少。', '',
        f'相同输入下已核对 full 与 stop 前向一致，第一批导数另与旧版逐步截断实现核对。全表 tanh 链式关系最大绝对误差为 {valid.max_chain_error.max():.3g}。'
        '明细还包括转向、正负饱和、原偏好均值、事故前子集及两条路径。weighted_gu_l2 仅在原路径对拼接导数乘 λ/[(1+λ)b_P]，不代表整网参数梯度。', '',
        '[逐节点统计](common_states.csv) · [配对与交互](common_pairs.csv) · [状态索引](common_ids.csv)', '',
        '在 C_v13 目录执行 `./cpu.sh common_states.py` 可增量复核新完成的节点。']
    tmp = ROOT/'COMMON.tmp'
    tmp.write_text('\n'.join(lines)+'\n')
    tmp.replace(ROOT/'COMMON.md')
    figure(main)


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    CACHE.mkdir(exist_ok=True, parents=True)
    (ROOT/'figures').mkdir(exist_ok=True)
    jobs = {}
    for version in VERSIONS:
        for seed in (1,2,3):
            for branch in BRANCHES:
                for step in STEPS:
                    key = (version, branch+str(seed), step)
                    path = committed(*key)
                    if path is not None:
                        jobs[key] = path
    stamp = CACHE/'published.json'
    signature = {'format':FORMAT, 'script':Path(__file__).stat().st_mtime_ns,
                 'nodes':{'_'.join(map(str,k)):v.stat().st_mtime_ns for k,v in jobs.items()}}
    if (stamp.exists() and json.loads(stamp.read_text())==signature and
            all((ROOT/name).is_file() for name in ('common_ids.csv','common_states.csv','common_pairs.csv',
                                                   'COMMON.md','figures/common_states.png'))):
        print('Common-state diagnostics current', len(jobs))
        return
    if not jobs:
        print('No completed fixed evaluations at diagnostic steps.')
        return
    d = pool()
    nodes = {}
    for key, ckpt in jobs.items():
        tag = '_'.join(map(str,key))
        file = CACHE/f'{tag}.npz'
        csv = CACHE/f'{tag}.csv'
        revision = f'{FORMAT}-{ckpt.stat().st_mtime_ns}'
        if file.is_file() and csv.is_file():
            with np.load(file, allow_pickle=False) as src:
                if str(src['revision']) == revision:
                    nodes[key] = pd.read_csv(csv), src['terms']
                    continue
        before = perf_counter()
        df, terms = evaluate(key, ckpt, d)
        nodes[key] = df, terms
        save_csv(df, csv)
        save_npz(file, terms=terms, revision=np.array(revision))
        gc.collect()
        print('Common-state diagnostics', tag, f'{perf_counter()-before:.1f}s', flush=True)
    stats = pd.concat([f for f,_ in nodes.values()], ignore_index=True)
    pairs = paired(nodes, len(d['maps']))
    save_csv(stats, ROOT/'common_states.csv')
    save_csv(pairs, ROOT/'common_pairs.csv')
    report(d, stats, pairs)
    tmp = stamp.with_suffix('.tmp')
    tmp.write_text(json.dumps(signature))
    tmp.replace(stamp)


if __name__ == '__main__':
    main()
