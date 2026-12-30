"""Verify the Pilot18 artifacts and summarize scenario-paired outcomes after completion."""
from monitor_5k import ROOT, OUT, read, progress, summarize, roster, row
import json
from hashlib import sha256
import numpy as np

ev=ROOT/'eval'
lock=json.loads((ev/'rosters/lock.json').read_text())
arms=['A','B','C','D','I909']
rng=np.random.default_rng(18003)
def digest(path):
    return sha256(path.read_bytes()).hexdigest()

def verify():
    assert 'PILOT18_COMPLETE' in (ROOT/'logs/full.log').read_text()
    windows=summarize(progress(),roster())
    assert len(windows)==70 and all(row(w) in OUT.read_text() for w in windows)
    ref=read(ROOT/'logs/rl.csv')
    assert len(ref)==70
    for w,r in zip(windows,ref):
        assert int(r['step'])==w['step']
        assert tuple(round(float(r[k])*int(r['n'])) for k in ['safe','incident','timeout'])==w['all']
    for arm in arms[:4]:
        p=ROOT/'formal'/arm
        d=json.loads((p/'complete.json').read_text())
        assert d['steps']==2560 and d['actor']==digest(p/'round9.pt') and d['policy']==digest(p/'policy.pt')
    seen={x['scenario_id'] for x in read(ROOT.parent/'manifests/train.csv')}
    lines=['# Pilot18 固定评测与校正记录','',
           '每种交通模式按场景合并 test、holdout、replication、unseen、extra。五组场景互不重复，均未出现在在线训练集。dev 来自在线训练场景，仅用于跟踪。','',
           'A 为校正基线。B 在转弯样本上加入轨迹损失，分别缩放纵向与转向梯度。C 在 B 的基础上限制更新步幅。D 进一步混入历史示范。I909 为历史对照。','',
           '近距大角指主车初始目标距离在 [2, 30) 米且方位角绝对值至少 25°。事故包括碰撞或越界。差值按未四舍五入的安全到达率计算，单位为百分点。95% 区间使用合并后的场景配对自助抽样 20,000 次，仅反映场景抽样波动。','']
    for split,n in lock['sizes'].items():
        p=ev/'rosters'/f'{split}.csv'
        ids={r['scenario_id'] for r in read(p)}
        assert len(ids)==n and digest(p)==lock['hashes'][split]
        if split!='dev':
            assert not seen.intersection(ids)
            seen.update(ids)
    scores={(r['traffic'],r['split'],r['arm'],r['subset']):r for r in read(ev/'scores.csv')}
    for t,title in [('womd','WOMD 回放'),('self','自博弈')]:
        lines.extend(['## '+title,'','| 范围 | 分支 | 安全到达 | 事故率 | 超时率 | 相对 A | 配对 95% 区间 |','|---|---|---:|---:|---:|---:|---:|'])
        data=[]
        for split,n in lock['sizes'].items():
            folder=ev/split/t
            rows=read(folder/'paired.csv')
            assert len(rows)==n
            for a in arms:
                meta=json.loads((folder/f'{a}.json').read_text())
                assert meta['output']==digest(folder/f'{a}.csv') and meta['manifest']==lock['hashes'][split]
                assert [sum(int(r[a])==j for r in rows) for j in range(4)]==meta['counts']
                for label in ('all','near'):
                    assert int(scores[t,split,a,label]['safe'])==sum(r[a]=='0' and r[label]=='1' for r in rows)
            if split!='dev':
                data.extend(rows)
        for sub,label in [('all','全部'),('near','近距大角')]:
            cases=[x for x in data if x[sub]=='1']
            base=np.array([x['A']=='0' for x in cases],dtype=int)
            for arm in arms:
                y=np.array([int(x[arm]) for x in cases])
                n=len(y)
                delta=(y==0).astype(int)-base
                probs=np.bincount(delta+1,minlength=3)/n
                draws=rng.multinomial(n,probs,size=20000)
                lo,hi=np.percentile((draws[:,2]-draws[:,0])*100/n,[2.5,97.5])
                suffix=f'{delta.mean()*100:+.2f} | [{lo:+.2f}, {hi:+.2f}]' if arm!='A' else '— | —'
                lines.append(f'| {label} | {arm} | {(y==0).mean():.2%} ({(y==0).sum()}/{n}) | {np.isin(y,[1,2]).mean():.2%} | {(y==3).mean():.2%} | {suffix} |')
        lines.extend(['','| 分组 | 场景数 | A | B | C | D | I909 |','|---|---:|---:|---:|---:|---:|---:|'])
        for split,n in lock['sizes'].items():
            lines.append(f'| {split} | {n} | '+' | '.join(format(float(scores[t,split,a,'all']['safe_pct']),'.2f')+'%' for a in arms)+' |')
        lines.append('')
    lines.extend(['## 校正期间的主车安全到达率','','每格按训练集 / 开发集排列，样本数分别为 7,953 和 768。各组共用前 256 次校正。','','| 更新数 | A | B | C | D |','|---:|---:|---:|---:|---:|'])
    track={(r['arm'],int(r['step']),r['split']):float(r['safe_pct']) for r in read(ROOT/'formal/checkpoints.csv') if r['group']=='all'}
    for k in range(0,2561,256):
        lines.append(f'| {k} | '+' | '.join(' / '.join(f'{track[arms[0] if k<=256 else a,k,s]:.2f}%' for s in ('train','dev')) for a in arms[:4])+' |')
    lines.extend(['','[每 5k 步在线记录](MONITOR_5K.md) · [各分组评测](eval/scores.csv) · [配对结果](eval/pairs.csv)',''])
    (ROOT/'SUMMARY_5K.md').write_text('\n'.join(lines))
    print('\n'.join(lines[:51]))

if __name__=='__main__':
    verify()
