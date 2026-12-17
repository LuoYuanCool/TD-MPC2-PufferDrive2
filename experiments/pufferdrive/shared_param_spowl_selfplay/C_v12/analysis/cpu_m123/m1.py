"""C_v12, first-life failure windows on the frozen fixed-set replay.

No trajectory is synthesized here. The native collector is the only source of
slot membership, contact identities and the intervention-specific DDR values.
"""
from base import OUT, np, pd

GROUPS = ('D1','B1','R1')
NAMES = ('collision','offroad','timeout','safe')
LABEL = dict(all='全车', collision='首碰撞', offroad='首出界', timeout='无事故超时',
             safe='无事故到达', incident='首次事故')
DIST = np.array(['<25','25–50','50–100','>=100'])
DRAWS = 20000
SEED = 1213


def fraction(a,b):
    return a/b if b else np.nan


def interval(value):
    ok = np.isfinite(value)
    low,high = np.quantile(value[ok],[.025,.975]) if ok.any() else (np.nan,np.nan)
    return dict(valid_draws=ok.sum(),low_pp=low,high_pp=high)


def ratio(x,y):
    return np.divide(x,y,out=np.full(len(x),np.nan),where=y>0)


def save(file, values):
    df = pd.DataFrame(values)
    df.to_csv(OUT/f'm1_{file}.csv',index=False,float_format='%.10g')
    return df


def strata(cars):
    yield 'all',np.ones(len(cars),bool)
    for value in DIST:
        yield value,(cars.band==value).to_numpy()
    for value in ['1–6','>=7']:
        yield 'controlled_'+value,(cars.population==value).to_numpy()


def outcomes(cars):
    yield 'all',np.ones(len(cars),bool)
    yield 'incident',cars.outcome.isin(['collision','offroad']).to_numpy()
    for value in NAMES:
        yield value,(cars.outcome==value).to_numpy()


def windows(x,group):
    t = x['tick'].astype(int)
    start = np.flatnonzero(t==0)
    v = (t==0).cumsum()-1
    end = np.r_[start[1:],len(t)]-1
    sc,track = x['scenario_id'],x['track_id']
    assert len(start)==1802 and len(np.unique(sc[start]))==256
    assert np.array_equal(t,np.arange(len(t))-start[v])
    assert np.array_equal(sc,sc[start[v]]) and np.array_equal(track,track[start[v]])
    assert np.array_equal(x['goal']|x['limit'],np.arange(len(t))==end[v])
    event = x['event']
    first = np.minimum.reduceat(np.where(event!=0,t,999),start)
    assert np.array_equal(x['clean'],t<=first[v])
    anchor = np.minimum(end,start+first)
    kind = np.where(event[anchor]==1,'collision',np.where(event[anchor]==2,'offroad',
        np.where(x['goal'][anchor],'safe','timeout')))
    initial = x['initial'][start]
    count = x['controlled'][start].astype(int)
    assert (initial>=100).sum()==272
    cars = pd.DataFrame(dict(group=group,scenario_id=sc[start],track_id=track[start],
        initial=initial,controlled=count,outcome=kind,frames=end-start+1,
        band=DIST[np.searchsorted([25,50,100],initial,side='right')],
        population=np.where(count<=6,'1–6','>=7'),tick=t[anchor],index=anchor,
        speed=x['speed'][anchor]))
    assert not cars.duplicated(['scenario_id','track_id']).any()
    # The event is observed *after* action t. Include o_t, never e_t or o_{t+1}.
    cum = np.r_[0,np.cumsum(x['any_zero'].astype(bool))]
    counts = {}
    for seconds in (1,2):
        length = np.minimum(t+1,seconds*10)
        counts[seconds] = cum[1:]-cum[np.arange(len(t))+1-length]
        cars[f'length_{seconds}s'] = length[anchor]
        cars[f'zero_{seconds}s'] = counts[seconds][anchor]
    return cars,v,start,end,counts


def matches(x,cars,v,counts,weights,stats):
    """One control, with replacement, chosen without using exposures or derivatives.

    Rank once for each case. In each scene bootstrap draw take the first
    eligible scene still present. Repeated copies of a scene have identical
    nearest controls. A switch of donor scene also changes the control history.
    """
    success = (cars.outcome=='safe').to_numpy()
    ticks = x['tick'].astype(int)
    speeds = x['speed'].astype(float)
    ids = np.arange(len(ticks))
    scene = np.unique(cars.scenario_id,return_inverse=True)[1].reshape(-1)
    distance = cars.initial.to_numpy(dtype=float)
    number = cars.controlled.to_numpy(dtype=float)
    group = cars.group.iloc[0]
    selected = np.full(len(cars),-1,int)
    den = np.zeros((3,DRAWS))
    dif = np.zeros((3,2,DRAWS))
    numerator = np.zeros((3,2))
    n = np.zeros(3,int)
    safe_frames = np.flatnonzero(success[v])
    hist = np.minimum(ticks+1,20)
    # Pre-index the availability constraint and deadline to avoid rescanning
    # all success frames for every case. Controls are observed decisions.
    by_tick = {i:safe_frames[(hist[safe_frames]==min(i+1,20)) &
                           (np.abs(ticks[safe_frames]-i)<=5)] for i in np.unique(ticks)}
    for row in np.flatnonzero(~success):
        anchor = cars['index'].iat[row]
        q = by_tick[ticks[anchor]]
        max_dist = max(10.,.2*distance[row])
        diff = np.column_stack([(distance[v[q]]-distance[row])/max_dist,
            (speeds[q]-speeds[anchor])/3.,(number[v[q]]-number[row])/2.,
            (ticks[q]-ticks[anchor])/5.])
        ok = (np.abs(diff)<=1).all(axis=1)
        if not ok.any():
            continue
        q = q[ok]
        cost = (diff[ok]**2).sum(axis=1)
        rank = np.lexsort((ids[q],cost,scene[v[q]]!=scene[row]))
        q = q[rank]
        selected[row] = q[0]
        # Retain only the closest eligible control from each donor scene.
        q = q[np.sort(np.unique(scene[v[q]],return_index=True)[1])]
        j = NAMES.index(cars.outcome.iat[row])
        n[j] += 1
        gaps = np.array([(counts[sec][anchor]>0)*1-(counts[sec][q]>0).astype(int) for sec in (1,2)])
        numerator[j] += gaps[:,0]
        mult = weights[:,scene[row]]
        pending = np.flatnonzero(mult)
        for k,donor in enumerate(scene[v[q]]):
            found = weights[pending,donor]>0
            r = pending[found]
            den[j,r] += mult[r]
            for s in (0,1):
                dif[j,s,r] += mult[r]*gaps[s,k]
            pending = pending[~found]
            if not pending.size:
                break
    for kind,jj in [('collision',[0]),('offroad',[1]),('incident',[0,1]),('timeout',[2])]:
        denom = n[jj].sum()
        for k in (0,1):
            delta = numerator[jj,k].sum()
            replicates = 100*ratio(dif[jj,k].sum(0),den[jj].sum(0))
            stats.append(dict(group=group,comparison='failure-control',outcome=kind,seconds=k+1,
                numerator=delta,denominator=denom,delta_pp=100*fraction(delta,denom),**interval(replicates)))
    out = cars.loc[~success].copy().reset_index(drop=True)
    pick = selected[~success]
    out['control_index'] = pick
    out['matched'] = ok = pick>=0
    out['same_scene'] = ok & (out.scenario_id.to_numpy()==x['scenario_id'][pick])
    for name in ['scenario_id','track_id','tick','speed','initial','controlled']:
        out['control_'+name] = pd.Series(x[name][pick]).where(ok)
    for s in (1,2):
        out[f'control_zero_{s}s'] = np.where(ok,counts[s][pick],np.nan)
    assert np.array_equal(hist[pick[ok]],hist[out['index'].to_numpy()[ok]])
    return out


def window_summary(cars,pairs):
    out = []
    for band,scope in strata(cars):
        for outcome,mask in outcomes(cars):
            if outcome=='all':
                continue
            q = cars.loc[scope&mask]
            m = pairs[pairs['index'].isin(q['index']) & pairs.matched]
            for s in (1,2):
                key = f'zero_{s}s'
                obs,ctrl = (m[key]>0).sum(),(m['control_'+key]>0).sum()
                out.append(dict(group=cars.group.iat[0],band=band,outcome=outcome,seconds=s,
                    n=len(q),any_zero=(q[key]>0).sum(),zero_frames=q[key].sum(),
                    available_frames=q[f'length_{s}s'].sum(),short_window=(q[f'length_{s}s']<10*s).sum(),
                    matched=len(m),unmatched=len(q)-len(m) if outcome!='safe' else np.nan,
                    coverage=fraction(len(m),len(q)) if outcome!='safe' else np.nan,
                    same_scene=m.same_scene.sum(),matched_zero=obs,control_zero=ctrl,
                    delta_pp=100*fraction(obs-ctrl,len(m))))
    return out



STAGES = {'moving':'场内有移动回放实体','visible':'移动回放实体进入邻车槽',
    'any_zero':'出现移动零速邻车槽','ddr':'推进后移动零速回放通过 DDR 基本筛选',
    'front':'通过前车几何筛选','ttc':'进入 TTC 几何计算',
    'contact_zero':'与移动零速回放实体碰撞'}
CONTACT = {'ctrl':'受控车','zero':'移动零速回放','other':'其他回放','static':'静态','unknown':'未知'}
DDR = {'lead_id':'限速前车选择','v_lead':'前车限速 m/s','v_ref':'参考速度 m/s','ttc_s':'截断 TTC 秒',
       'risk':'TTC 风险','p_max':'进度上限','progress':'裁剪进度','drive':'驾驶奖励','total':'总奖励'}
EPS = 1e-7


def exposures(x,cars,start):
    group = cars.group.iat[0]
    out = []
    for stage in STAGES:
        k = x[stage].astype(bool)
        cars[stage] = np.add.reduceat(k.astype(int),start)
        cars[stage+'_clean'] = np.add.reduceat((k&x['clean']).astype(int),start)
    for band,sub in strata(cars):
        for outcome,category in outcomes(cars):
            sel = sub&category
            if not sel.any():
                continue
            mask = sel.nonzero()[0]
            sid = cars.scenario_id.to_numpy()
            scenes,n = np.unique(sid[mask]).size,len(mask)
            for part,denom,suffix in [('life',cars.frames,''),('at_risk',cars.tick+1,'_clean')]:
                f = denom.to_numpy()[mask].sum()
                for stage in STAGES:
                    cnt = cars[stage+suffix].to_numpy()[mask]
                    sample = mask[cnt>0]
                    s = np.unique(sid[sample]).size
                    out.append(dict(group=group,band=band,outcome=outcome,period=part,
                       stage=stage,scenes=s,scene_n=scenes,cars=len(sample),car_n=n,frames=cnt.sum(),frame_n=f,
                       scene_rate=s/scenes,car_rate=len(sample)/n,frame_rate=cnt.sum()/f))
    return out


def contacts(x,cars,start,end):
    # A vehicle may first leave the road and only later have its first collision.
    arr = np.column_stack([x['contact_'+k].astype(bool) for k in CONTACT])
    hit = x['event']==1
    first_hit = np.minimum.reduceat(np.where(hit,np.arange(len(hit)),len(hit)),start)
    eligible = first_hit<=end
    cars['first_collision'] = np.where(eligible,first_hit-start,-1)
    obj = np.zeros((len(cars),len(CONTACT)),bool)
    obj[eligible] = arr[first_hit[eligible]]
    obj[eligible&~obj.any(axis=1),-1] = True
    for j,k in enumerate(CONTACT):
        cars['first_contact_'+k] = obj[:,j]
    rows = []
    for band,sub in strata(cars):
        for label,m in [('first_collision',eligible),('first_incident_collision',(cars.outcome=='collision').to_numpy())]:
            q = obj[sub&m]
            rows.append(dict(group=cars.group.iat[0],band=band,population=label,car_n=len(q),
                             any_object=q.any(axis=1).sum(),multiple_classes=(q.sum(axis=1)>1).sum(),
                             **dict(zip(CONTACT,q.sum(axis=0)))))
    return rows


def pooling(x,group):
    rows = []
    for name,slots in [('partner',31),('road',128)]:
        valid = x[name+'_valid']
        win = x[name+'_win']
        tie = x[name+'_tie']
        both = (valid>0)&(valid<slots)
        assert ((win.astype(int)+tie<=64)&(valid>=0)&(valid<=slots)).all()
        for period,mask in [('life',np.ones(len(both),bool)),('at_risk',x['clean'])]:
            k = both&mask
            den = 64*k.sum()
            rows.append(dict(group=group,branch=name,period=period,frames=mask.sum(),slots=slots,
                empty_frames=(mask&(valid==0)).sum(),full_frames=(mask&(valid==slots)).sum(),
                mixed_frames=k.sum(),channels=den,strict=win[k].sum(),tie=tie[k].sum(),
                strict_rate=fraction(win[k].sum(),den),tie_rate=fraction(tie[k].sum(),den)))
    return rows


def ddr(x,cars,start):
    rows = []
    group = cars.group.iat[0]
    all_frames = np.ones(len(x['tick']),bool)
    for mode,mask in [('fix',x['ddr']),('clear',x['arrival'])]:
        for field in DDR:
            orig = x['orig_'+field].astype(float)
            alt = x[mode+'_'+field].astype(float)
            categorical = field=='lead_id'
            delta = alt-orig
            valid = np.isfinite(orig)&np.isfinite(alt)
            changed = valid&(np.abs(delta)>EPS)
            if field in ('lead_id','total','risk','v_ref'):
                cars[mode+'_'+field+'_changed'] = np.add.reduceat(changed.astype(int),start)
            if field in ('drive','total'):
                cars[mode+'_'+field+'_delta'] = np.add.reduceat(np.where(valid,delta,0.),start)
                cars[mode+'_'+field+'_abs'] = np.add.reduceat(np.where(valid,np.abs(delta),0.),start)
            for subset,scope in [('life',all_frames),('at_risk',x['clean']),('eligible',mask)]:
                use = valid&scope
                k = changed&scope
                bycar = np.logical_or.reduceat(k,start)
                nc = np.logical_or.reduceat(use,start)
                q = delta[k]
                n = use.sum()
                row = dict(group=group,variant=mode,field=field,period=subset,frames=n,
                   missing=scope.sum()-n,changed=k.sum(),changed_rate=fraction(k.sum(),n),
                   cars=bycar.sum(),car_n=nc.sum(),scenes=cars.scenario_id[bycar].nunique(),
                   scene_n=cars.scenario_id[nc].nunique())
                if categorical:
                    row.update(acquired=((orig<0)&k).sum(),lost=((alt<0)&k).sum(),
                               switched=((orig>=0)&(alt>=0)&k).sum())
                else:
                    row.update(increased=(q>0).sum(),decreased=(q<0).sum(),sum_delta=delta[use].sum(),
                        mean_delta=fraction(delta[use].sum(),n),mean_abs=fraction(np.abs(delta[use]).sum(),n),
                        changed_mean=q.mean() if q.size else np.nan,
                        changed_abs=np.abs(q).mean() if q.size else np.nan,
                        changed_p95=np.quantile(np.abs(q),.95) if q.size else np.nan,
                        max_abs=np.abs(delta[use]).max() if n else np.nan)
                rows.append(row)
    return rows


def paired(cars,weights,stats):
    """Common draws, all vehicles, random denominators. Differences are D minus comparator."""
    keys = ['scenario_id','track_id']
    frames = {k:v.set_index(keys,verify_integrity=True).sort_index() for k,v in cars.items()}
    main = frames['D1']
    n = len(main)
    ids = main.index.get_level_values(0).factorize(sort=True)[0]
    def by_scene(y):
        return np.bincount(ids,weights=y.astype(float),minlength=256)
    def rows(c):
        yield 'safe',c.outcome.eq('safe').to_numpy()
        yield 'incident',c.outcome.isin(['collision','offroad']).to_numpy()
        yield 'timeout',c.outcome.eq('timeout').to_numpy()
        yield 'first_collision_zero',c.first_contact_zero.to_numpy()
        for name in [*STAGES,'any_zero_clean','fix_total_changed','clear_total_changed']:
            yield name,c[name].to_numpy()>0
    for key,base in frames.items():
        if key=='D1':
            continue
        assert main.index.equals(base.index) and np.allclose(main.initial,base.initial)
        left,right = dict(rows(main)),dict(rows(base))
        delta = np.stack([by_scene(left[k].astype(int)-right[k].astype(int)) for k in left],axis=1)
        replicates = 100*(weights@delta)/(weights@np.bincount(ids))[:,None]
        for j,k in enumerate(left):
            change = int(left[k].sum())-int(right[k].sum())
            stats.append(dict(group='D1',comparison='D1-'+key,outcome=k,numerator=change,denominator=n,
                lhs=left[k].sum(),rhs=right[k].sum(),delta_pp=100*change/n,**interval(replicates[:,j])))
    # Exposure percentages in windows have different eligible denominators per model.
    rates = {}
    for key,c in frames.items():
        nums,dens,labels = [],[],[]
        for outcome,m in outcomes(c):
            if outcome=='all':
                continue
            for seconds in (1,2):
                labels.append((outcome,seconds))
                nums.append(by_scene(m & (c[f'zero_{seconds}s'].to_numpy()>0)))
                dens.append(by_scene(m))
        nums,dens = np.stack(nums,axis=1),np.stack(dens,axis=1)
        a,b = weights@nums,weights@dens
        for j,(outcome,s) in enumerate(labels):
            point = 100*fraction(nums[:,j].sum(),dens[:,j].sum())
            draws = 100*ratio(a[:,j],b[:,j])
            rates[key,outcome,s] = point,draws
            stats.append(dict(group=key,comparison='window_rate',outcome=outcome,seconds=s,
                numerator=nums[:,j].sum(),denominator=dens[:,j].sum(),delta_pp=point,**interval(draws)))
    for key in frames:
        if key=='D1':
            continue
        for label,s in labels:
            a,adraws = rates['D1',label,s]
            b,bdraws = rates[key,label,s]
            stats.append(dict(group='D1',comparison='window_D1-'+key,outcome=label,seconds=s,
                lhs=a,rhs=b,delta_pp=a-b,**interval(adraws-bdraws)))



def subset(df, **kwargs):
    m = np.ones(len(df),bool)
    for key,value in kwargs.items():
        m &= df[key].eq(value).to_numpy()
    return df.loc[m]


def one(df, **kwargs):
    sub = subset(df,**kwargs)
    assert len(sub)==1,(kwargs,len(sub))
    return sub.iloc[0]


def chance(n,d):
    return f'{int(n):,}/{int(d):,}（{n/d:.1%}）' if d else 'NA'


def ci(r):
    if not np.isfinite(r.delta_pp):
        return 'NA'
    return f'{r.delta_pp:+.2f} [{r.low_pp:+.2f}, {r.high_pp:+.2f}]'


def plot(windows,ddr):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.font_manager import FontProperties
    from pathlib import Path
    path = Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    if path.exists():
        plt.rcParams.update({'font.family':FontProperties(fname=path).get_name(),'axes.unicode_minus':False})
    fig,(a,b) = plt.subplots(1,2,figsize=(10,4.6),layout='constrained')
    data = subset(windows,group='D1',band='all',seconds=2).set_index('outcome')
    y = np.arange(3)
    names = NAMES[:3]
    for i,k in enumerate(names):
        v = data.loc[k]
        if not v.matched:
            continue
        p,q = 100*v.matched_zero/v.matched,100*v.control_zero/v.matched
        a.plot([q,p],[i,i],color='#98a5b3',lw=2,zorder=0)
        a.scatter([q],[i],facecolor='white',edgecolor='#006e74',s=100,
                  label='成功对照' if not i else None,linewidth=2)
        a.scatter([p],[i],color='#b24a25',s=45,label='失败车' if not i else None)
    a.set_yticks(y,[f'{LABEL[k]}\n{int(data.loc[k].matched)} 对' for k in names])
    a.set(xlim=(-2,102),ylim=(2.5,-.5),xlabel='至少一次移动零速暴露（%）')
    a.legend(loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(.5,-.29))
    a.set_title('动作前 2 秒内的暴露',loc='left')
    effects = subset(ddr,group='D1',period='life',variant='fix')
    rates = 100*effects.changed_rate.to_numpy()
    b.barh(range(len(rates)),rates,color=['#28618a' if f!='total' else '#b24a25' for f in effects.field])
    b.set_yticks(range(len(rates)),[DDR[k] for k in effects.field])
    b.invert_yaxis()
    b.set_xlim(0,max(1.,1.32*max(rates)))
    for i,r in enumerate(rates):
        b.annotate(f'{r:.2f}%',(r,i),xytext=(4,0),textcoords='offset points',va='center',fontsize=9)
    b.set_xlabel('发生变化的自车帧占全程比例（%）')
    b.set_title('仅替换回放速度后重算 DDR',loc='left')
    for ax in (a,b):
        ax.spines[['top','right','left']].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis='x',alpha=.2)
        ax.tick_params(axis='y',length=0)
    fig.suptitle('D1 固定集 300K · 窗口暴露和逐帧奖励变化',fontsize=14)
    fig.savefig(OUT/'m1.png',dpi=170,bbox_inches='tight')
    plt.close(fig)


def report(groups,ex,win,ct,dd,po,stats):
    exp = subset(ex,group='D1',band='all',period='life',outcome='all')
    inc = one(win,group='D1',band='all',seconds=2,outcome='incident')
    c = one(ct,group='D1',band='all',population='first_incident_collision')
    gain = one(dd,group='D1',field='total',period='life',variant='fix')
    obs = one(exp,stage='any_zero')
    p = ['# M1　回放速度缺失出现在哪些交互中','',
         f'固定集 300K 复跑包括 {"、".join(groups)}。D1 有 {chance(obs.cars,obs.car_n)} 辆车至少一次看到移动零速邻车。'
         f'首次事故前含当步的 2 秒内有 {chance(inc.any_zero,inc.n)} 辆事故车遇到这种暴露。'
         f'首次事故为碰撞的车中，{chance(c.zero,c.car_n)} 辆的碰撞对象包括移动零速回放实体。'
         f'仅替换推进后回放速度再计算 DDR，总奖励改变 {chance(gain.changed,gain.frames)} 个自车帧。'
         '暴露、接触和奖励变化的分母不同，无法由这些数量推算修复后能救回几辆车。','',
         '![移动零速暴露与奖励变化](m1.png)','',
         '## 观测、奖励和接触分开计数','',
         '固定集保留圈内起步车。下表按 D1 完整首生去重，有一次即计入该车及其场景。'
         '自车帧指单辆车的一次真实决策，同帧多个回放实体只计一次。'
         '观测取动作前，速度槽是按邻车自身朝向带符号的速率，反归一化后以 m/s 计。'
         '参考速度模长至少 1 m/s 且观测速率绝对值至多 0.05 m/s 计作移动零速。'
         'DDR 取物理推进后的邻车快照，前车筛选与 TTC 计算可重叠。'
         '碰撞对象依据原生接触或同帧等价几何判定，与最近邻无关。','',
         '| D1 全程 | 场景 | 首生车 | 自车帧 |','|---|---:|---:|---:|']
    for v in exp.itertuples():
        p += [f'| {STAGES[v.stage]} | {chance(v.scenes,v.scene_n)} | {chance(v.cars,v.car_n)} | {chance(v.frames,v.frame_n)} |']
    p += ['','按首次事故类型分组，事故与到达同帧判事故。以下类别按对象类别对车辆去重，'
          '一车同帧碰到多类对象时行和可超过分母。首次碰撞另含先出界后碰撞。'
          '接触时的对象归类不能独立证明同一对象此前进入过观测。','',
          '| 组 | 统计时点 | 碰撞车 | 受控车 | 移动零速回放 | 其他回放 | 静态 | 未知 | 多类 |',
          '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for v in subset(ct,band='all').itertuples():
        label = '首生首次碰撞' if v.population=='first_collision' else '首事故为碰撞'
        p += [f'| {v.group} | {label} | {v.car_n} | {v.ctrl} | {v.zero} | {v.other} | {v.static} | {v.unknown} | {v.multiple_classes} |']
    p += ['','## 动作前窗口与成功对照','',
          '以事故动作为 t，无事故超时或成功取最后动作。按 0.1 秒一步，1 秒窗口取 o(t−9) 至 o(t)，2 秒取 o(t−19) 至 o(t)。'
          '仅回看已有的连续首生观测。事故动作后的事件用于分组，后继观测不用来判暴露。'
          '短窗口保留，不用零填充。成功车的未匹配列以其自身结束为准。','',
          '分别在各模型内，从全程无事故到达车的所有真实决策中选对照，允许重复使用。要求 2 秒窗口实际长度相同，'
          '初距差不超过 10 米和失败车初距 20% 中较大者，速度差不超过 3 m/s，剩余时限差不超过 0.5 秒，'
          '受控车数差不超过 2。先选同场景，再按四项差除以各自上限后的平方和最小选取，并列取较早记录。'
          '暴露和梯度均不参与选对照。这里只描述匹配后关联，仍可能受未观测差异影响。','',
          '| 组 | 结局 | 秒 | 全部暴露 | 短窗车 | 匹配覆盖 | 未匹配 | 同场景 | 匹配后暴露 / 对照 | 差及 95% 区间（百分点） |',
          '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for v in subset(win,band='all').itertuples():
        if v.group!='D1' and (v.seconds!=2 or v.outcome=='safe'):
            continue
        a = f'| {v.group} | {LABEL[v.outcome]} | {v.seconds} | {chance(v.any_zero,v.n)} | {v.short_window} |'
        if v.outcome=='safe':
            p += [a+' — | — | — | — | — |']
        else:
            effect = one(stats,group=v.group,outcome=v.outcome,comparison='failure-control',seconds=v.seconds)
            p += [a+f' {chance(v.matched,v.n)} | {int(v.unmatched)} | {v.same_scene} | {v.matched_zero} / {v.control_zero} | {ci(effect)} |']
    p += ['','D1 首次事故车的 2 秒窗按初距、受控车数分别分层，分层取失败车属性。','',
          '| 分层 | 暴露 / 事故车 | 匹配 / 事故车 | 匹配后暴露 / 对照 | 差（百分点） |',
          '|---|---:|---:|---:|---:|']
    for v in subset(win,group='D1',outcome='incident',seconds=2).itertuples():
        if v.band=='all':
            continue
        label = v.band.replace('controlled_','受控车 ') if v.band.startswith('controlled') else v.band+' 米'
        pp = f'{v.delta_pp:+.2f}' if v.matched else 'NA'
        p += [f'| {label} | {chance(v.any_zero,v.n)} | {v.matched} / {v.n} | {v.matched_zero} / {v.control_zero} | {pp} |']
    p += ['','同一组 20,000 次原始场景重抽保留场景内所有车和两个模型，按每次抽得的车数重算比例，'
          '取 2.5% 与 97.5% 分位。对照匹配在每次重抽时按可用场景重新选取，若候选均未抽到则该次不计该对。'
          '区间只反映 Seed 1 的场景不确定性。下表差值方向为 D1 减同种子参照。','',
          '| 对照 | 全车无事故到达 | 全车事故 | 事故前 2 秒暴露 | 全程有 DDR 总奖励变化的车辆 |',
          '|---|---:|---:|---:|---:|']
    for g in groups:
        if g=='D1':
            continue
        name = 'D1-'+g
        vals = [one(stats,comparison=name,outcome=k) for k in ('safe','incident','fix_total_changed')]
        vals.insert(2,one(stats,comparison='window_'+name,outcome='incident',seconds=2))
        p += [f'| {name} | '+' | '.join(map(ci,vals))+' |']
    p += ['','## 固定动作与轨迹后的 DDR 差值','',
          '每项从相同的推进后快照单独重算。fix 只修正移动零速回放实体，clear 只假设将同帧到达的其他受控车速度清零。'
          '原始 DDR 在到达清零前已截取速度，clear 用于辨别时序影响。'
          '前车指限速约束最强的前车，v_lead 是该约束给出的限速。差值取重算减原始，绝对变化超过 10⁻⁷ 计作改变。'
          '下表分母为 D1 全程可用自车帧。ID 无数值增减意义，详表另列新增、失去、换车。','',
          '| 改动 | 量 | 改变帧 / 总帧 | 增 / 减 | 全帧均差 | 改变帧平均绝对差 | 改变帧绝对差 P95 |',
          '|---|---|---:|---:|---:|---:|---:|']
    for v in subset(dd,group='D1',period='life').itertuples():
        a = f'| {v.variant} | {DDR[v.field]} | {chance(v.changed,v.frames)} |'
        if v.field=='lead_id':
            p += [a+' — | — | — | — |']
        else:
            b = f'{v.changed_abs:.5g} | {v.changed_p95:.5g}' if v.changed else '— | —'
            p += [a+f' {int(v.increased)} / {int(v.decreased)} | {v.mean_delta:+.5g} | {b} |']
    p += ['','## 空槽最大池化','',
          '仅同时含有效槽和空槽的帧进入通道分母，每帧 64 通道。平局指最大空槽值与最大有效槽值相同。','',
          '| 组 | 类型 | 无有效槽帧 / 全帧 | 全有效帧 | 混合帧 | 空槽严格胜出 | 平局 |',
          '|---|---|---:|---:|---:|---:|---:|']
    for v in subset(po,period='life').itertuples():
        p += [f'| {v.group} | {v.branch} | {chance(v.empty_frames,v.frames)} | {v.full_frames} | {v.mixed_frames} | '
              f'{chance(v.strict,v.channels)} | {chance(v.tie,v.channels)} |']
    p += ['','[逐车明细](m1_cars.csv) · [暴露](m1_exposure.csv) · [接触](m1_contacts.csv) · '
          '[窗口](m1_windows.csv) · [匹配帧](m1_matches.csv) · [场景配对区间](m1_paired.csv) · '
          '[奖励](m1_ddr.csv) · [空槽](m1_pool.csv)']
    (OUT/'m1.md').write_text('\n'.join(p)+'\n')


def run():
    weights = np.random.default_rng(SEED).multinomial(256,np.full(256,1./256),size=DRAWS).astype(np.int16)
    data,stats = {},[]
    all_matches,all_ex,all_dd,all_po,all_ct,all_win = [],[],[],[],[],[]
    flags = ['clean','goal','limit','arrival',*STAGES,*['contact_'+key for key in CONTACT]]
    fields = ['tick','scenario_id','track_id','event','initial','controlled','speed',*flags,
        *[f'{mode}_{key}' for mode in ('orig','fix','clear') for key in DDR],
        *[f'{obj}_{key}' for obj in ('partner','road') for key in ('valid','win','tie')]]
    for g in GROUPS:
        with np.load(OUT/f'fixed_{g}.npz',allow_pickle=False) as f:
            x = {name:f[name].reshape(-1) for name in dict.fromkeys(fields)}
        for name in flags:
            x[name] = x[name].astype(bool)
        cars,v,start,end,counts = windows(x,g)
        q = matches(x,cars,v,counts,weights,stats if g!="R1" else [])
        all_matches.append(q)
        if g=="R1":continue  # Only M2 uses this local-policy control.
        all_win.extend(window_summary(cars,q))
        all_ct.extend(contacts(x,cars,start,end))
        all_ex.extend(exposures(x,cars,start))
        all_dd.extend(ddr(x,cars,start))
        all_po.extend(pooling(x,g))
        data[g] = cars
        print(g, 'M1 matched',q.matched.sum(),'of',len(q), 'same scene',q.same_scene.sum(),flush=True)
        del x
    save('matches',pd.concat(all_matches,ignore_index=True))
    save('cars',pd.concat(data.values(),ignore_index=True))
    ex,dd = save('exposure',all_ex),save('ddr',all_dd)
    po,ct = save('pool',all_po),save('contacts',all_ct)
    win = save('windows',all_win)
    paired(data,weights,stats)
    tab = save('paired',stats)
    plot(win,dd)
    report(tuple(data),ex,win,ct,dd,po,tab)


if __name__=='__main__':
    run()

