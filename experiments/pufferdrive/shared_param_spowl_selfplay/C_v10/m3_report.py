"""M3. Paired risk on training maps, plus PID feedback, lag and fixed-set trends."""
import json
from pathlib import Path
from time import monotonic
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from m3 import ROOT,OUT,STEPS,MODES,logs,WINDOW,WARM,LANES,saveframe,atomic_write_json
from driving_stats import read,draws_for
from C_v7.figures_cv7 import THEME,GRID
from C_v9.intervention_report import table,take,ci
from common_sp import atomic_write_text

KEY=['scenario_id','track_id']
NAMES=['确定＋默认','确定＋混合','随机＋默认','随机＋混合']
B=json.loads((ROOT/'R/configs/calibration.json').read_text())['b_P']
CLOCKS=range(STEPS[0],STEPS[-1]+1,5000)


def readall(tag):
    return pd.DataFrame([r for g in ('shared','R') for r in logs(tag,g)])


def prep():
    f=readall('feedback')
    e=readall('episodes')
    e['at']=e.world_steps-WARM-LANES+1
    e['incident']=e.episode_cost>0
    e['safe_success']=e.success&~e.incident
    e['timeout']=~e.success
    e['dnf']=e.timeout&~e.incident
    e['collision']=e.collision_steps>0
    e['offroad']=e.offroad_steps>0
    assert not e.duplicated(['map_id','track_id']).any()
    assert e.replay_episode.diff().iloc[1:].eq(1).all()
    assert e['at'].is_monotonic_increasing
    # Matched inputs for the true collection cohort. Use absolute pre-action speed
    # from observations to avoid the native post-reach zeroing of vehicle speed.
    d=torch.load(ROOT/'R/checkpoints/resume.pt',mmap=True,map_location='cpu',weights_only=False)
    assert d['gradient_updates']==300000
    r=d['replay']
    arr=r['fields']
    spans=np.array(list(r['spans'])[-len(e):])
    assert spans[0,0]>=r['total_rows']-r['capacity']
    starts=spans[:,0]%r['capacity']
    ends=(spans.sum(1)-1)%r['capacity']
    for tag,indices,col in [('episode',starts,'replay_episode'),('map_id',starts,'map_id'),
                            ('collection_world_step',ends,'world_steps')]:
        np.testing.assert_array_equal(arr[tag].numpy()[indices],e[col])
    np.testing.assert_array_equal(spans[:,1],e.episode_length+1)
    e['start_goal_distance']=arr['initial_goal_distance'].numpy()[starts]
    idx=np.arange(spans[0,0],r['total_rows'])%r['capacity']
    speed=np.abs(arr['obs'].numpy()[idx,2].astype(float))*100.
    speed[np.cumsum(spans[:,1])-1]=0.
    e['pre_speed']=np.add.reduceat(speed,spans[:,0]-spans[0,0])/e.episode_length
    del d,r,arr
    f['physical_budget']=B*f.d_k
    f['physical_ema']=B*f.ema_cost
    f['mean_age']=f['at']-e['at'].rolling(WINDOW).mean().iloc[f.vehicles-1].to_numpy()
    f['oldest_age']=f['at']-e['at'].iloc[np.maximum(f.vehicles-WINDOW,0)].to_numpy()
    np.testing.assert_allclose(f.feedback*B,f.p_obs,atol=1e-12)
    rk=f[f['at']>250000].copy()
    fresh=e[e['at']>250000].groupby('at').incident.agg(['size','mean'])
    np.testing.assert_array_equal(fresh.index,rk['at'])
    np.testing.assert_allclose(fresh['mean'],rk.new_rate,atol=1e-12)
    np.testing.assert_array_equal(fresh['size'],rk.new_vehicles)
    np.testing.assert_allclose(e.incident.rolling(WINDOW).mean().iloc[rk.vehicles-1],rk.p_obs,atol=1e-12)
    decay=.01
    prev=f.ema_cost.shift(1)
    np.testing.assert_allclose(f.ema_cost.iloc[1:],((1-decay)*prev+decay*f.feedback).iloc[1:],atol=1e-12)
    f=f[f['at']>245000].copy()
    f['fresh_recomputed']=f['at'].map(e.groupby('at').incident.mean())
    saveframe(f,OUT/'pid_refresh.csv')
    grad=pd.DataFrame(logs('m1'))
    times=[]
    for k in CLOCKS:
        group='shared' if k==250000 else 'R'
        fixed=read(group,k)
        hist=e[e['at']<=k]
        current=hist[hist['at']>k-5000]
        cols=('p_obs','q_obs','d_k','feedback','ema_cost','physical_ema','physical_budget','I','beta',
              'lambda_pid','lambda_eff','mean_age','oldest_age')
        x=f[f['at']<=k].iloc[-1]
        model=torch.load(ROOT/group/'checkpoints'/f'step-{k:08d}.pt',weights_only=False,mmap=True,map_location='cpu')
        win=np.array(model['learner']['safety_course']['window'])
        assert x.vehicles==len(hist) and len(win)==WINDOW
        np.testing.assert_array_equal(win>0,hist.tail(WINDOW).incident)
        rec={c:float(x[c]) for c in cols}
        rec.update(step=k,last_refresh=int(x['at']),fresh_n=len(current),fresh_rate=current.incident.mean(),
                   latest_window_start=int(hist['at'].iloc[-WINDOW]),latest_window_n=WINDOW)
        g=grad[(grad.step>k-5000)&(grad.step<=k)]
        rec['grad_samples']=len(g)
        for key in ('g_R','g_T','g_C','g_effective','g_explicit','g_CS','g_TL','cos_SL'):
            rec[key]=g[key].mean()
        for a,data,sp in [('train',current,'pre_speed'),('fixed',fixed,'average_speed')]:
            long=data.start_goal_distance>=100
            for suffix,sel in [('S',~long),('L',long),('all',~long|long)]:
                sub=data.loc[sel]
                rec[f'{a}_{suffix}_n']=len(sub)
                rec[f'{a}_{suffix}_speed']=sub[sp].mean()
                for field in ('safe_success','incident','timeout','dnf'):
                    rec[f'{a}_{suffix}_{field}']=sub[field].mean()
        times.append(rec)
    ts=pd.DataFrame(times)
    saveframe(ts,OUT/'timeline.csv')
    return e,ts


def paired(e):
    fields=['incident','safe_success','collision','offroad','timeout','dnf','average_speed']
    p=pd.read_csv(OUT/'frozen.csv',dtype={'scenario_id':str},float_precision='round_trip')
    models={(int(k),m):d.set_index(KEY,verify_integrity=True).sort_index() for (k,m),d in p.groupby(['step','mode'])}
    ref=models[250000,'sample_mixed']
    assert len(models)==12 and ref.index.is_unique
    for code,d in models.items():
        assert d.index.equals(ref.index)
        for key in ['lane','agent_slot','map_id','start_goal_distance','start']:
            np.testing.assert_array_equal(d[key],ref[key])
    map_ids=ref.reset_index().drop_duplicates('map_id').set_index('map_id').scenario_id
    e=e.copy()
    e['scenario_id']=e.map_id.map(map_ids)
    e=e[e.scenario_id.notna()].set_index(KEY,verify_integrity=True)
    np.testing.assert_allclose(ref.loc[e.index,'start_goal_distance'],e.start_goal_distance,atol=1e-5)
    np.testing.assert_array_equal(ref.loc[e.index,'lane'],e.env_id)
    np.testing.assert_array_equal(ref.loc[e.index,'agent_slot'],e.agent_slot)
    np.testing.assert_allclose(ref.loc[e.index,['w_progress','w_comfort','w_risk']].to_numpy(),np.vstack(e.condition),atol=1e-6)
    e['average_speed']=np.nan
    saveframe(e.reset_index()[KEY+['at','replay_episode','episode_length','pre_speed','start_goal_distance']+fields[:-1]],OUT/'observed.csv')
    # Main fixed training map comparison includes every R scene that started
    # after the 250K split, irrespective of the historical outcome or duration.
    cohorts={'R_starts':ref[ref.start>250000].index}
    complete=ref[(ref.start>250000)&(ref.start<=300000-89*16)]
    cohorts['R_horizon']=complete.index
    for k in STEPS:
        done=e[e['at']<=k]
        cohorts[f'pid_{k}']=done.tail(WINDOW).index
        cohorts[f'current_{k}']=done[done['at']>k-5000].index
    points,contrasts=[],[]
    for cohort,index in cohorts.items():
        d=ref.loc[index]
        if cohort.startswith('pid'):assert len(d)==WINDOW
        ids,draws=draws_for(d)
        maps=ids.get_indexer(index.get_level_values(0))
        arms=list(models)
        historical=cohort.startswith(('pid','current'))
        if historical:arms+= [(0,'collected')]
        dat=[(e if k==0 else models[k,m]).loc[index] for k,m in arms]
        def intervals(v,base,field):
            lo,hi=np.quantile(v[1:],[.025,.975])
            base[field]=v[0]
            base[field+'_lo']=lo
            base[field+'_hi']=hi
        for band,mask in [('all',np.ones(len(d),bool)),('<100',d.start_goal_distance.to_numpy()<100),
                          ('≥100',d.start_goal_distance.to_numpy()>=100)]:
            meta=dict(cohort=cohort,band=band,n=int(mask.sum()),scenes=len(np.unique(maps[mask])),
                      from_R=int((d.logged_from_start.to_numpy()&mask).sum()))
            if not meta['n']:continue
            agg=np.zeros((len(ids),len(arms)*len(fields)+1))
            x=np.column_stack([z[fields].to_numpy(float)[mask] for z in dat]+[np.ones(meta['n'])])
            np.add.at(agg,maps[mask],x)
            sample=draws@agg
            sample=sample[sample[:,-1]>0]
            rates=(sample[:,:-1]/sample[:,-1:]).reshape(len(sample),len(arms),len(fields))
            for i,(k,m) in enumerate(arms):
                row=dict(meta,step=k,mode=m)
                for j,key in enumerate(fields):intervals(rates[:,i,j],row,key)
                points.append(row)
            def effect(tag,weights):
                row=dict(meta,contrast=tag)
                g=sum(weight*rates[:,arms.index(k)] for k,weight in weights)
                for j,key in enumerate(fields):
                    intervals(g[:,j],row,key)
                    if key!='average_speed':row['net_'+key]=round(g[0,j]*meta['n'])
                contrasts.append(row)
            for k in STEPS:
                for key,l,r in [('noise_default',2,0),('noise_mixed',3,1),
                                ('pref_det',1,0),('pref_sample',3,2),('joint',3,0)]:
                    effect(f'{k}_{key}',[((k,MODES[l]),1),((k,MODES[r]),-1)])
                effect(f'{k}_interaction',[((k,MODES[j]),w) for j,w in enumerate([1,-1,-1,1])])
                if historical:
                    effect(f'{k}_frozen_minus_history',[((k,MODES[3]),1),((0,'collected'),-1)])
            for l,r in ((275000,250000),(300000,275000),(300000,250000)):
                for m in MODES:effect(f'{l}_{r}_{m}',[((l,m),1),((r,m),-1)])
    p,q=pd.DataFrame(points),pd.DataFrame(contrasts)
    cover=ref.loc[cohorts['R_starts']]
    coverage=[]
    for k in STEPS:
        z=models[k,'sample_mixed'].loc[cover.index]
        count=int(z.episode_length.sum())
        observed=int(np.minimum(z.historical_steps,z.episode_length).sum())
        coverage.append(dict(step=k,first_steps=count,logged_steps=observed,noise_coverage=observed/count,
                             full_noise_lives=int((z.historical_steps>=z.episode_length).sum()),n_lives=len(z)))
    saveframe(pd.DataFrame(coverage),OUT/'coverage.csv')
    saveframe(p,OUT/'means.csv')
    saveframe(q,OUT/'effects.csv')
    return p,q


def plot(ts,p):
    with plt.rc_context(THEME):
        fig,axes=plt.subplots(2,2,figsize=(11.4,7.8))
        ax=axes[0,0]
        x=ts.step/1000.
        blue='#1267AA'
        orange='#BB570F'
        grey='#687887'
        teal='#188367'
        for key,name,color in [('fresh_rate','新增首生',grey),('p_obs','2,048 车',blue),
                              ('physical_ema','EMA',orange),('physical_budget','物理预算',teal)]:
            ax.plot(x,ts[key]*100,label=name,color=color,ls='--' if key=='physical_budget' else '-',
                    marker='o' if key=='fresh_rate' else None,ms=3)
        ax.set_title('R 训练反馈与预算',loc='left')
        ax.set_ylabel('事故概率（%）')
        ax=axes[0,1]
        for m,name,color in zip(MODES,NAMES,[blue,teal,grey,orange]):
            s=p[(p.cohort=='R_starts')&(p.band=='all')&(p['mode']==m)]
            ax.plot(s.step/1000,s.incident*100,label=name,color=color,marker='o',ms=4)
        ax.set_title('固定 R 训练场景，切换动作与偏好',loc='left')
        ax.set_ylabel('事故车占比（%）')
        ax=axes[1,0]
        ax.plot(x,ts.lambda_pid,label='PID 乘子',c=grey)
        ax.plot(x,ts.lambda_eff,label='有效乘子',c=blue,marker='o',ms=3)
        ax.plot(x,ts.I,label='积分项',c=orange)
        ax.set_ylabel('乘子及积分项')
        ax.set_title('显式约束强度',loc='left')
        ax=axes[1,1]
        ax.plot(x,ts.fixed_L_safe_success*100,label='长途安全到达',color=blue,marker='o',ms=3)
        ax.plot(x,ts.fixed_S_safe_success*100,label='中短途安全到达',color=teal)
        ax.plot(x,ts.fixed_L_timeout*100,label='长途超时',color=orange)
        ax.set_ylabel('首生车辆占比（%）')
        ax.set_title('固定验证集的默认确定性策略',loc='left')
        for i,ax in enumerate(axes.flat):
            ax.grid(axis='y',color=GRID,lw=.7)
            ax.set_xlim(248,302)
            ax.set_xticks([250,275,300] if i==1 else [250,260,270,280,290,300])
            ax.legend(loc='lower left',bbox_to_anchor=(-.02,1.0),ncol=4 if i!=1 else 2,fontsize=9,
                      handlelength=1.5,columnspacing=1.)
            ax.set_title(ax.get_title(loc='left'),loc='left',pad=(47 if i==1 else 30))
            if i>=2: ax.set_xlabel('累计更新数（千次）')
        fig.tight_layout(h_pad=2.,w_pad=2.)
        for fmt in ('png','pdf'):
            fig.savefig(ROOT/f'figures/09_m3.{fmt}',dpi=180,facecolor='white',bbox_inches='tight')
        plt.close(fig)


def report(ts,p,q):
    lines=['## M3　训练反馈、驾驶偏好与冻结策略风险','']
    r=json.loads((OUT/'runtime.json').read_text())
    f=json.loads((OUT/'first_call.json').read_text())
    g=ts.iloc[1:]
    lines.append(f'R 的 2,048 辆窗口在各评估节点的平均历史跨度为 {g.mean_age.min()/1000:.1f}K–{g.mean_age.max()/1000:.1f}K 次更新，最旧车辆距最后一次反馈有 {g.oldest_age.min()/1000:.1f}K–{g.oldest_age.max()/1000:.1f}K 次更新。EMA 又以 0.01 更新。训练中只有新车完成首生才刷新反馈，下一次刷新前保持乘子。')
    lines.append('')
    lines.append(f'每辆车首个生命周期内至少发生一次事故记 1。当前新增事故率按最近 5K 内结束的车辆等权，按完成顺序保存，含短轨迹。滚动概率 p 与物理预算 b_P × d 比较，b_P = {B:.8f}。PID 输入是 p / b_P，其 EMA 与 d 比较。表内乘子和积分取节点前最近一次刷新，梯度取本 5K 窗口内每 2K 采样的显式安全项参数梯度范数均值，已含预算、有效乘子和共同分母。共享起点无此梯度采样。')
    table(lines,['K','新增车','新增事故','滚动 p','物理预算','p/b_P','EMA','d','积分','λ_PID','λ_eff','安全梯度'],
          [[int(s.step/1000),int(s.fresh_n),f'{s.fresh_rate:.2%}',f'{s.p_obs:.2%}',f'{s.physical_budget:.2%}',f'{s.feedback:.3f}',f'{s.ema_cost:.3f}',
            f'{s.d_k:.3f}',f'{s.I:.4f}',f'{s.lambda_pid:.4f}',f'{s.lambda_eff:.4f}',f'{s.g_effective:.5f}' if s.grad_samples else '—'] for s in ts.itertuples()])
    lines.append('下表每格依次为平均速度（m/s）、无事故到达率和超时率。训练列取该 5K 内完成的首生车，以 Replay 实际动作前速度绝对值先车内后车间平均。验证列为该节点固定场景的确定性默认偏好，沿用动作后清零前速度。除速度采样时刻外，场景及驾驶条件也不同。')
    def driv(s,prefix):
        return f"{s[prefix+'_speed']:.2f} / {s[prefix+'_safe_success']:.1%} / {s[prefix+'_timeout']:.1%}"
    table(lines,['K','训练 <100 m','训练 ≥100 m','验证 <100 m','验证 ≥100 m'],
          [[int(s.step/1000),*[driv(s,name) for name in ['train_S','train_L','fixed_S','fixed_L']]] for _,s in ts.iterrows()])
    t=take(ts,step=270000)
    slope=take(ts,step=280000)
    tail=take(ts,step=300000)
    lines.extend([f'270K 时固定集无事故到达率跌至 {t.fixed_all_safe_success:.2%}，有效乘子为 {t.lambda_eff:.4f}，处于各观测节点低位。当时固定集长途车速 {t.fixed_L_speed:.2f} m/s，过去 5K 训练长途车速为 {t.train_L_speed:.2f} m/s。280K 时新增车事故率升至 {slope.fresh_rate:.2%}，滚动值为 {slope.p_obs:.2%}。到 300K，新增车事故率已回到 {tail.fresh_rate:.2%}，但积分项由 270K 的 {t.I:.4f} 升至 {tail.I:.4f}。早期掉点与显式乘子同步激增的解释缺少支持，后期控制器仍反映历史风险。单条时序无法证明控制器造成了策略退化。',''])
    lines.append('![PID 反馈与策略变化](figures/09_m3.png)')
    lines.append('')
    lines.append('### 固定训练图的动作与偏好干预')
    points=p[(p.cohort=='R_starts')&(p.band=='all')]
    a=points.iloc[0]
    lines.append(f'三份冻结权重、四种控制方式用同一批 R 分叉后新开的 {a.scenes:,} 张训练图和 {a.n:,} 辆全车首生。无论原轨迹在 300K 时是否结束，均从相同原生起点驱动至全部首生结束。首生后重生车仍参与交互。')
    table(lines,['K','动作＋偏好','事故率 % [95% CI]','安全到达率','超时率','速度 m/s','长途安全到达率'],
          [[k//1000,name,ci(d,'incident',100,2,False),f'{d.safe_success:.2%}',f'{d.timeout:.2%}',f'{d.average_speed:.2f}',
            f"{take(p,cohort='R_starts',band='≥100',step=k,mode=m).safe_success:.2%}"] for k in STEPS for m,name in zip(MODES,NAMES)
            for d in [take(points,step=k,mode=m)]])
    lines.append('以下事故率差以百分点计，正值表示更多车辆发生事故。交互为混合偏好下的噪声增量减去默认偏好下的噪声增量。全部区间按场景聚类配对重抽 20,000 次，同次保留所有车辆与策略。')
    def c(k,m):
        return ci(take(q,cohort='R_starts',band='all',contrast=f'{k}_{m}'),'incident',100,2)
    table(lines,['K','随机−确定（默认）','随机−确定（混合）','混合−默认（确定）','混合−默认（随机）','交互'],
          [[k//1000,*[c(k,m) for m in ['noise_default','noise_mixed','pref_det','pref_sample','interaction']]] for k in STEPS])
    table(lines,['策略变化','动作＋偏好','事故率差','安全到达率差','净增安全车','超时率差','速度差 m/s'],
          [[f'{k//1000}K−{j//1000}K',name,ci(d,'incident',100,2),ci(d,'safe_success',100,2),int(d.net_safe_success),ci(d,'timeout',100,2),ci(d,'average_speed',1,2)]
           for k,j in [(275000,250000),(300000,275000),(300000,250000)] for m,name in zip(MODES,NAMES)
           for d in [take(q,cohort='R_starts',band='all',contrast=f'{k}_{j}_{m}')]])
    lines.append('### 保留反馈窗口内每一辆车')
    lines.append('对各节点最后 2,048 辆及最近 5K 内完成车辆，重放其训练地图，从同一起点把整场策略固定为当前权重，仍按混合偏好采样动作。严格沿用原反馈车辆身份，保留重放中完成时间发生变化的车辆。由历史策略下的完成时刻定义样本，因而这是条件比较，不能替代对新开场景的总体评估。')
    table(lines,['K','范围','车辆','有完整起点采样记录','历史事故率','冻结事故率','冻结−历史百分点','净增事故车','净增安全车'],
          [[k//1000,scope,v.n,v.from_R,f'{w.incident:.2%}',f'{v.incident:.2%}',ci(d,'incident',100,2),int(d.net_incident),int(d.net_safe_success)]
           for k in STEPS for s,scope in [('pid','2,048 窗'),('current','5K 新增')] for j in [f'{s}_{k}']
           for v,w,d in [(take(p,cohort=j,band='all',step=k,mode='sample_mixed'),take(p,cohort=j,band='all',step=0,mode='collected'),
                          take(q,cohort=j,band='all',contrast=f'{k}_frozen_minus_history'))]])
    sm=q[(q.band=='all')&(q.cohort=='R_starts')]
    j=take(sm,contrast='300000_250000_sample_mixed')
    d=take(sm,contrast='300000_250000_det_default')
    noise=take(sm,contrast='300000_joint')
    early=take(sm,contrast='275000_250000_det_default')
    late=take(sm,contrast='300000_275000_det_default')
    fixed=take(p,cohort='pid_300000',band='all',step=300000,mode='sample_mixed')
    lag=take(q,cohort='pid_300000',band='all',contrast='300000_frozen_minus_history')
    lines.append(f'**探索与偏好。** 同图从 250K 到 300K，确定默认的安全到达率变化 {ci(d,"safe_success",100,2)} 个百分点，随机混合变化 {ci(j,"safe_success",100,2)} 个百分点。300K 随机混合相对确定默认的事故率变化 {ci(noise,"incident",100,2)} 个百分点。三个节点上切换动作噪声或偏好的事故率差区间均跨零，未找到足以解释策略退化的独立效应。')
    lines.append('')
    lines.append(f'**分段表现。** 250K 到 275K，确定默认的事故率变化 {ci(early,"incident",100,2)} 个百分点，超时率变化 {ci(early,"timeout",100,2)} 个百分点。275K 到 300K，事故率差 {ci(late,"incident",100,2)} 个百分点已难区分方向，超时率仍上升 {ci(late,"timeout",100,2)} 个百分点。两段均有降速和安全到达损失，后一段没有同等明确的事故减少。')
    lines.append('')
    lines.append(f'**反馈偏差。** 300K 的 2,048 辆车按当时策略陆续完成时，滚动事故率 {tail.p_obs:.2%} 高于物理预算 {tail.physical_budget:.2%}。把同图同车全部切到 300K 冻结策略，随机混合事故率为 {ci(fixed,"incident",100,2,False)}%，配对下降 {-int(lag.net_incident)} 辆，差 {ci(lag,"incident",100,2)} 个百分点。冻结值的区间覆盖预算，不能确认已满足约束。历史反馈高于当前重放支持窗口滞后解释，但更换整场策略也改变了周车交互、重生与结束时刻，无法单独识别积分项或滞后的因果贡献。')
    lines.append('')
    lines.append(f'**重采样边界。** 按地图、原环境槽、车辆、原生时钟重建首生起点。首生偏好全部取训练记录，重生按车辆生命周期序号复用偏好。随机动作按该时刻原 CUDA 状态及原批大小重建高斯噪声，再按槽位与相对时刻分配。分叉后首个采集批次的 {f["cars"]} 辆有效首生车，与 Replay 的动作最大误差 {f["max_abs"]:.2g}。250K 之前公共段没有逐帧 CUDA 记录，反事实在原场景结束后新增的时刻也没有记录。这些时刻采用同图同车共用的固定噪声，新出现的重生序号按原分布共用随机偏好。250K 窗的差值还包含噪声重采样差异。')
    lines.append('')
    coverage=pd.read_csv(OUT/'coverage.csv')
    lines.append('分叉后新开的训练图中，随机混合模式在 250K、275K、300K 的首生动作沿用实际采集噪声的比例依次为 '+'、'.join(f'{v:.2%}' for v in coverage.noise_coverage)+'。其余动作使用共同固定的补充噪声。')
    lines.append('')
    lines.append(f'含三份历史窗口，三权重四模式共 {r["maps"]:,} 张训练图、{r["vehicles"]:,} 个首生起点、{r["total_transitions"]:,} 次全车转移、{r["first_life_transitions"]:,} 次首生转移。分批运行耗时 {r["wall_seconds"]:.1f} 秒，峰值分配显存 {r["gpu_bytes"]/2**30:.2f} GiB。未更新任何模型或 PID。详见 [反馈](analysis/m3/pid_refresh.csv)、[时间对齐](analysis/m3/timeline.csv)、[冻结评估](analysis/m3/means.csv)和[配对差](analysis/m3/effects.csv)。')
    atomic_write_text(ROOT/'reports/m3.md','\n'.join(lines)+'\n')


if __name__=='__main__':
    t=monotonic()
    e,ts=prep()
    p,q=paired(e)
    plot(ts,p)
    report(ts,p,q)
    atomic_write_json(OUT/'statistics.json',dict(seconds=monotonic()-t,draws=20000,scopes=int(len(q))))
